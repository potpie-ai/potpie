"""ECS image entry point. Migrations run as a separate, one-off task."""

import argparse
import asyncio
import os
import tempfile
from datetime import datetime
from pathlib import Path

import uvicorn

from potpie_context_engine.ledger_service.app import configured_store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["serve", "migrate", "collect"], default="serve", nargs="?"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="potpie-ledger-") as temp:
        directory = Path(temp)
        if ca := os.environ.get("LEDGER_DB_CA_PEM"):
            ca_file = directory / "rds-ca.pem"
            ca_file.write_text(ca)
            os.environ["PGSSLROOTCERT"] = str(ca_file)
        if args.command == "migrate":
            _, store = configured_store()
            start = os.environ.get("LEDGER_HISTORY_FROM")
            store.migrate(history_from=datetime.fromisoformat(start) if start else None)
            return
        if args.command == "collect":
            from potpie_context_engine.ledger_service.collector import run

            binding, store = configured_store()
            asyncio.run(
                run(
                    store,
                    binding,
                    os.environ["GITHUB_APP_ID"],
                    os.environ["GITHUB_APP_PRIVATE_KEY"],
                )
            )
            return
        cert, key = directory / "target.pem", directory / "target.key"
        cert.write_text(os.environ["LEDGER_TLS_CERT_PEM"])
        key.write_text(os.environ["LEDGER_TLS_KEY_PEM"])
        key.chmod(0o600)
        uvicorn.run(
            "potpie_context_engine.ledger_service.app:create_app",
            factory=True,
            host="0.0.0.0",
            port=8443,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            access_log=False,
        )  # noqa: S104 -- ECS task target


if __name__ == "__main__":
    main()
