"""The SDK against the native programs.

``POTPIE_BIN`` names the folder with ``potpie`` and ``potpie-daemon``. The
default is what ``cargo build -p potpie-cli -p potpie-daemon`` makes.
"""

# ruff: noqa: S101, S603, S607 - a test asserts, and starts the programs.

from __future__ import annotations

import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from potpie_sdk import PotpieClient, _client

ROOT = Path(__file__).parents[3]
PROGRAMS = Path(os.environ.get("POTPIE_BIN", ROOT / "target" / "debug"))
DECISION = "Retry webhooks three times"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A new user, whose `potpie` is the one under test.

    The home has a short path, as `~/.potpie` has. Each daemon of such a home
    listens on the same socket.
    """
    for name in list(os.environ):
        if name.startswith(("CONTEXT_ENGINE_", "POTPIE_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{PROGRAMS}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "local")
    with tempfile.TemporaryDirectory(dir="/tmp") as short:  # noqa: S108
        home = Path(short)
        potpie(home, "pot", "create", "shop", "--use")
        yield home
        subprocess.run(["potpie", "--home", home, "daemon", "stop"], check=False)


def potpie(home: Path, *arguments: str) -> None:
    subprocess.run(["potpie", "--home", home, *arguments], check=True)


def test_it_starts_the_daemon_and_survives_a_restart(home: Path) -> None:
    client = PotpieClient(home=home)
    written = client.record("decision", DECISION, details={"rationale": "they fail"})
    assert written.ok, written
    potpie(home, "daemon", "restart")
    found = client.search("webhooks")
    assert found.ok, found
    assert DECISION in json.dumps(found.value["items"])
    potpie(home, "daemon", "stop")
    assert client.status().ok


def test_a_change_of_everything_needs_a_confirmation(home: Path) -> None:
    client = PotpieClient(home=home, pot="shop")
    assert client.record("decision", DECISION, details={"rationale": "x"}).ok
    refused = client.reset_context()
    assert not refused.ok
    assert refused.error.code == "destructive_intent_invalid"
    assert DECISION in json.dumps(client.search("webhooks").value)
    assert client.reset_context(confirm=True).ok
    assert DECISION not in json.dumps(client.search("webhooks").value)


def test_a_host_names_what_is_wrong(home: Path) -> None:
    missing = PotpieClient(home=home, pot="nope").search("webhooks")
    assert missing.error.code == "pot_not_found"
    unknown = PotpieClient(home=home).call("host.pot_list")
    assert unknown.error.code == "not_implemented"
    asked = {"query": "webhooks", "colour": "red"}
    field = PotpieClient(home=home).call("search", asked)
    assert field.error.code == "request_fields_unsupported"


def test_without_potpie_it_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    failed = PotpieClient(home=tmp_path / "none").search("webhooks")
    assert failed.error.code == "potpie_not_installed"
    assert "docs.potpie.ai" in failed.error.recommended_next_action


def test_a_lost_reply_is_never_sent_again() -> None:
    received = []

    class Silent(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            received.append(self.rfile.readline())

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Silent) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = PotpieClient(url=f"http://127.0.0.1:{server.server_address[1]}")
        write = client.record("decision", DECISION)
        assert (write.error.retry_posture, len(received)) == ("unknown", 1)
        read = client.search("webhooks")
        assert (read.error.retry_posture, len(received)) == ("safe", 2)
        server.shutdown()


@pytest.mark.parametrize(
    "url", ["http://potpie.example.com", "http://127.0.0.1.example.com", "ftp://a.b"]
)
def test_a_key_never_goes_over_plain_http(url: str) -> None:
    with pytest.raises(ValueError, match="https"):
        PotpieClient(url=url, token="key")  # noqa: S106


def test_a_method_sends_only_what_it_was_given() -> None:
    sent = []

    class Recorded(PotpieClient):
        def call(self, operation, payload=None, *, confirm=False):
            sent.append((operation, payload, confirm))

    client = Recorded()
    client.search("webhooks", max_items=0, include=[])
    client.host_repo_default_clear(repo="acme/web")
    client.resource_rm(doc="runbook", confirm=True)
    assert sent == [
        ("search", {"query": "webhooks", "include": [], "max_items": 0}, False),
        ("host.repo_default_clear", {"repo": "acme/web"}, False),
        ("resource_rm", {"doc": "runbook"}, True),
    ]


def test_the_client_knows_the_catalog() -> None:
    schema = subprocess.run([PROGRAMS / "potpie", "schema"], capture_output=True)
    generated = subprocess.run(
        [sys.executable, ROOT / "sdk" / "python" / "generate.py", "--check"],
        input=schema.stdout,
        capture_output=True,
    )
    assert generated.returncode == 0, generated.stderr.decode()
    contracts = ROOT / "tests" / "contracts" / "protocol_requests"
    released = contracts / "potpie-2.1.0.json"
    released = json.loads(released.read_text())
    assert released["operation_catalog_fingerprint"] == _client.CATALOG_FINGERPRINT
