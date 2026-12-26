"""The SDK against the native programs.

``POTPIE_BIN`` names the folder with ``potpie`` and ``potpie-daemon``. The
default is what ``cargo build -p potpie-cli -p potpie-daemon`` makes.
"""

# ruff: noqa: S101, S603, S607 - a test asserts, and starts the programs.

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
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
    refused = client.call("reset_context")
    assert not refused.ok
    assert refused.error.code == "destructive_intent_invalid"
    assert DECISION in json.dumps(client.search("webhooks").value)
    assert client.call("reset_context", confirm=True).ok
    assert DECISION not in json.dumps(client.search("webhooks").value)


def test_a_host_names_what_is_wrong(home: Path) -> None:
    missing = PotpieClient(home=home, pot="nope").search("webhooks")
    assert missing.error.code == "pot_not_found"
    for operation in ("host.pot_list", "daemon.shutdown"):
        unknown = PotpieClient(home=home).call(operation)
        assert unknown.error.code == "not_implemented"
    field = PotpieClient(home=home).search("webhooks", colour="red")
    assert field.error.code == "request_fields_unsupported"


def test_a_repository_never_means_the_active_pot(home: Path) -> None:
    url = "https://example.invalid/team/beta"
    potpie(home, "pot", "create", "beta", "--repo", url)

    def record(repository: str, summary: str) -> _client.Outcome:
        client = PotpieClient(home=home, repository=repository)
        return client.record("decision", summary, details={"rationale": "x"})

    assert record(url, DECISION).ok
    for wrong in ("https://example.invalid/team/btea", "not-a-repo"):
        refused = record(wrong, wrong)
        assert not refused.ok
        assert refused.error.code == "repository_not_registered"
    found = PotpieClient(home=home, pot="beta").search("webhooks")
    assert DECISION in json.dumps(found.value)
    assert PotpieClient(home=home, pot="shop").status().value["counts"]["claims"] == 0


def test_the_daemon_and_the_pot_have_a_status(home: Path) -> None:
    client = PotpieClient(home=home)
    assert client.call("daemon.status").value["lifecycle_state"] == "ready"
    assert client.status().value["backend_ready"]


def test_a_large_document_is_refused_and_not_uncertain(home: Path) -> None:
    client = PotpieClient(home=home)
    meta = {
        "sections": [
            {
                "slug": "all",
                "title": "All",
                "summary": "Everything",
                "chunks": [{"seq": seq, "label": str(seq)} for seq in range(400)],
            }
        ]
    }
    files = {f"all/{seq:04}.txt": f"{seq} " + "word " * 1200 for seq in range(400)}
    files["meta.json"] = json.dumps(meta)
    # It is larger than the 2 MiB that the web framework allows by itself.
    done = client.call("resource_import", {"doc": "large", "files": files})
    assert done.ok, done
    files["all/0000.txt"] = "x" * (65 << 20)
    refused = client.call("resource_import", {"doc": "huge", "files": files})
    assert refused.error.code == "request_too_large"
    assert refused.error.retry_posture == "not_applicable"


@pytest.mark.parametrize(
    "transport",
    [
        {"kind": "tcp", "address": "127.0.0.1"},
        {"kind": "tcp", "address": "127.0.0.1", "port": 70000},
        {"kind": "tcp", "address": "192.0.2.1", "port": 80},
        {"kind": "pipe", "address": "x"},
        {},
        [],
        None,
    ],
)
def test_broken_discovery_is_a_failure(tmp_path: Path, transport: object) -> None:
    discovery, credential = (
        tmp_path / "discovery.json",
        tmp_path / "daemon.credential",
    )
    client = PotpieClient(home=tmp_path, start_daemon=False)
    assert client.status().error.code == "host_unreachable"
    credential.write_text("k" * 64)
    credential.chmod(0o600)
    if transport is None:
        discovery.mkdir()
    else:
        found = {"schema_version": 1, "instance_id": "i", "transport": transport}
        discovery.write_text(json.dumps(found))
        discovery.chmod(0o600)
    assert client.status().error.code == "local_state_unreadable"


def test_a_managed_host_is_asked_for_the_pot_of_a_repository() -> None:
    asked = []

    class Host(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            request = json.loads(body)
            asked.append((request["operation"], request["selector"]))
            is_known = request["payload"].get("repo") == "github.com/acme/shop"
            value = {"repo_default_pot_id": "pot_shop" if is_known else None}
            answer = {
                "request_id": request["request_id"],
                "outcome": {"ok": True, "value": value},
            }
            raw = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_: object) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Host) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        known = PotpieClient(url=url, repository="github.com/acme/shop")
        assert known.record("decision", DECISION).ok
        assert asked[-1] == ("record", {"kind": "explicit", "value": "pot_shop"})
        wrong = PotpieClient(url=url, repository="github.com/acme/shpo")
        refused = wrong.record("decision", DECISION)
        assert refused.error.code == "repository_not_registered"
        assert asked[-1][0] == "host.pot_list"
        server.shutdown()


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


def test_the_client_knows_the_catalog() -> None:
    contracts = ROOT / "tests" / "contracts"
    catalog = json.loads((contracts / "operation_schema_baseline.json").read_text())
    reads = {
        name
        for name, operation in catalog["operations"].items()
        if operation["safety"] == "shared_context_read"
    }
    assert reads == _client.READS
    released = contracts / "protocol_requests" / "potpie-2.1.0.json"
    released = json.loads(released.read_text())
    assert released["operation_catalog_fingerprint"] == _client.CATALOG_FINGERPRINT
