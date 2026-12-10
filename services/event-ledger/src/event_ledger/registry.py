"""Capture registrations shared by all receivers, independent of the event database."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from botocore.exceptions import ClientError

from event_ledger.transport import aws_client, identity_hash


def registration_id(feed, account, source):
    return identity_hash([feed, account, source])


def capture_enabled(value):
    if value not in {"active", "stopped"}:
        raise ValueError("invalid capture registration")
    return value == "active"


class S3Registry:
    def __init__(self, client, bucket, namespace):
        self.client = client
        self.bucket = bucket
        self.prefix = f"registrations/v1/{namespace}/"

    def enabled(self, key):
        response = self.client.head_object(Bucket=self.bucket, Key=self.prefix + key)
        return capture_enabled(response["Metadata"].get("capture"))

    def write(self, key, *, stop):
        # A repeating migration can create an absent registration but cannot reopen one.
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=self.prefix + key,
                Body=b"",
                Metadata={"capture": "stopped" if stop else "active"},
                **({} if stop else {"IfNoneMatch": "*"}),
            )
        except ClientError as exc:
            if stop or exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise


class DirectoryRegistry:
    """Use one durable POSIX mount shared by every API replica and operator."""

    def __init__(self, directory):
        self.directory = directory

    def enabled(self, key):
        return capture_enabled((self.directory / key).read_text(encoding="ascii"))

    def write(self, key, *, stop):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / key
        with NamedTemporaryFile(dir=self.directory, delete=False) as temp:
            name = Path(temp.name)
            try:
                os.fchmod(temp.fileno(), 0o640)
                temp.write(b"stopped" if stop else b"active")
                temp.flush()
                os.fsync(temp.fileno())
                if stop:
                    os.replace(name, target)
                else:
                    try:
                        os.link(name, target)
                    except FileExistsError:
                        pass
                fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                name.unlink(missing_ok=True)


def configured_registry():
    bucket = os.getenv("LEDGER_REGISTRY_BUCKET")
    folder = os.getenv("LEDGER_REGISTRY_DIR")
    namespace = os.getenv("LEDGER_REGISTRY_NAMESPACE", "default")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", namespace):
        raise ValueError("invalid capture registry namespace")
    if bool(bucket) == bool(folder):
        raise ValueError(
            "set exactly one of LEDGER_REGISTRY_BUCKET and LEDGER_REGISTRY_DIR"
        )
    if bucket:
        return S3Registry(aws_client("s3"), bucket, namespace)
    path = Path(folder)
    if not path.is_absolute():
        raise ValueError("use an absolute directory for the shared capture registry")
    return DirectoryRegistry(path / namespace)


def stop_capture(registry, key):
    # Do not claim successful removal against an empty or misconfigured registry.
    if registry.enabled(key):
        registry.write(key, stop=True)
    if registry.enabled(key):
        raise RuntimeError("capture stop was not confirmed")


def provision_registrations(stores):
    registry = configured_registry()
    for store in stores:
        with store.connect() as db:
            (erased,) = db.execute(
                "SELECT erased_at IS NOT NULL FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                store.key,
            ).fetchone()
        key = registration_id(*store.key)
        registry.write(key, stop=erased)
        enabled = registry.enabled(key)
        if erased and enabled:
            raise RuntimeError("erased stream still has an active capture registration")
