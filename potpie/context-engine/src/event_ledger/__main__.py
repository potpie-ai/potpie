"""ECS image entry point. Migrations run as a separate, one-off task."""

import argparse
import logging
import os
import tempfile
from pathlib import Path

import uvicorn

from event_ledger.service import configured_store


def main():
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("event_ledger").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["serve", "migrate", "recover"], default="serve", nargs="?"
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
            store.migrate()
            return
        if args.command == "recover":
            from event_ledger.recovery import run

            binding, store = configured_store()
            run(
                binding,
                store,
                os.environ["GITHUB_APP_ID"],
                os.environ["GITHUB_APP_PRIVATE_KEY"],
            )
            return
        cert, key = directory / "target.pem", directory / "target.key"
        cert.write_text(os.environ["LEDGER_TLS_CERT_PEM"])
        key.write_text(os.environ["LEDGER_TLS_KEY_PEM"])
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
