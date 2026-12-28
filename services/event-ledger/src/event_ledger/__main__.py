"""ECS image entry point. Migrations run as a separate, one-off task."""

import argparse
import logging
import os
import tempfile
from pathlib import Path

import uvicorn
from psycopg.conninfo import conninfo_to_dict

from event_ledger.registry import (
    configured_registry,
    provision_registrations,
    registration_id,
)
from event_ledger.managed import database_dsn, database_schema, setting
from event_ledger.service import bindings_for, configured_stores, enabled_providers


def main():
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("event_ledger").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "api",
            "admin",
            "collector",
            "dispatcher",
            "migrate",
            "check-existing",
            "migrate-existing",
            "serve",
            "recover",
        ],
        default="api",
        nargs="?",
    )
    parser.add_argument("admin_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    extra = args.admin_args
    if extra and args.command != "admin":
        parser.error("unexpected command arguments")
    with tempfile.TemporaryDirectory(prefix="potpie-ledger-") as temp:
        directory = Path(temp)
        if ca := os.environ.get("LEDGER_DB_CA_PEM"):
            ca_file = directory / "rds-ca.pem"
            ca_file.write_text(ca)
            os.environ["PGSSLROOTCERT"] = str(ca_file)
        if args.command == "admin":
            from event_ledger.admin import main as administer

            administer(extra)
            return
        if args.command in {"check-existing", "migrate-existing"}:
            from event_ledger.existing_schema import run

            run(apply=args.command == "migrate-existing")
            return
        if args.command == "migrate":
            if admin := os.environ.get("DATABASE_ADMIN_SECRET_ARN"):
                runtime_user = conninfo_to_dict(
                    database_dsn(os.environ["DATABASE_SECRET_ARN"])
                )["user"]
                admin_dsn = database_dsn(admin)
                if runtime_user == conninfo_to_dict(admin_dsn)["user"]:
                    raise ValueError(
                        "use separate runtime and migration database logins"
                    )
                stores = configured_stores(admin_dsn)
                options = {"managed_grant": (database_schema(), runtime_user)}
            else:
                if os.environ.get("DATABASE_SECRET_ARN") and not os.environ.get(
                    "DATABASE_URL"
                ):
                    raise ValueError(
                        "the managed migration requires DATABASE_ADMIN_SECRET_ARN"
                    )
                stores = configured_stores()
                options = {"runtime_role": os.getenv("LEDGER_RUNTIME_ROLE") or None}
            stores[0].migrate(other_keys=[s.key for s in stores[1:]], **options)
            provision_registrations(stores)
            return
        if args.command == "dispatcher":
            from event_ledger.dispatcher import run as dispatch

            dispatch()
            return
        if args.command in {"collector", "recover"}:
            from event_ledger.recovery import run

            if "github" not in enabled_providers():
                return
            from event_ledger.store import Store
            from event_ledger.transport import QueueTransport
            from event_ledger.writer import runtime_dsn

            send = QueueTransport.from_env().send
            registry = configured_registry()
            failed = 0
            for binding in bindings_for("github"):
                try:
                    if not registry.enabled(
                        registration_id(
                            binding.feed_id, binding.account, binding.source
                        )
                    ):
                        continue
                    run(
                        binding,
                        Store(runtime_dsn(), binding),
                        setting("GITHUB_APP_ID", "app_id"),
                        setting("GITHUB_APP_PRIVATE_KEY", "private_key"),
                        send,
                    )
                except Exception as exc:
                    failed += 1
                    logging.getLogger(__name__).error(
                        "ledger_recovery_failed error=%s", type(exc).__name__
                    )
            if failed:
                raise RuntimeError(f"recovery failed for {failed} bindings")
            return
        cert, key = directory / "target.pem", directory / "target.key"
        from event_ledger.target_tls import keypair

        certificate, private_key = keypair()
        cert.write_bytes(certificate)
        key.write_bytes(private_key)
        key.chmod(0o600)
        uvicorn.run(
            "event_ledger.service:create_app",
            factory=True,
            host="0.0.0.0",  # noqa: S104 -- private ECS target
            port=8443,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            access_log=False,
        )


if __name__ == "__main__":
    main()
