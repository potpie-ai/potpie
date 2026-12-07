"""ECS image entry point. Migrations run as a separate, one-off task."""

import argparse
import logging
import os
import tempfile
from pathlib import Path

import uvicorn
from psycopg.conninfo import conninfo_to_dict

from event_ledger.managed import database_dsn, database_schema, setting
from event_ledger.service import configured_store, enabled_providers


def main():
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("event_ledger").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "api",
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
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="potpie-ledger-") as temp:
        directory = Path(temp)
        if ca := os.environ.get("LEDGER_DB_CA_PEM"):
            ca_file = directory / "rds-ca.pem"
            ca_file.write_text(ca)
            os.environ["PGSSLROOTCERT"] = str(ca_file)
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
                for provider in enabled_providers():
                    _, store = configured_store(admin_dsn, name=provider)
                    store.migrate(managed_grant=(database_schema(), runtime_user))
            else:
                if os.environ.get("DATABASE_SECRET_ARN") and not os.environ.get(
                    "DATABASE_URL"
                ):
                    raise ValueError(
                        "the managed migration requires DATABASE_ADMIN_SECRET_ARN"
                    )
                for provider in enabled_providers():
                    _, store = configured_store(name=provider)
                    store.migrate(runtime_role=os.getenv("LEDGER_RUNTIME_ROLE") or None)
            return
        if args.command == "dispatcher":
            from event_ledger.dispatcher import run as dispatch

            dispatch()
            return
        if args.command in {"collector", "recover"}:
            from event_ledger.recovery import run

            if "github" not in enabled_providers():
                return
            binding, store = configured_store()
            run(
                binding,
                store,
                setting("GITHUB_APP_ID", "app_id"),
                setting("GITHUB_APP_PRIVATE_KEY", "private_key"),
            )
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
            host="0.0.0.0",
            port=8443,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            access_log=False,
        )  # noqa: S104 -- ECS task target


if __name__ == "__main__":
    main()
