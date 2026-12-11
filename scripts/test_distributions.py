"""Install verified CI artifacts and exercise the product outside the checkout."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from distribution_manifest import load_artifacts, require_product_pair, select_wheel


PROFILES = {
    "base": {"potpie": "", "potpie-context-engine": "", "potpie-parsing": ""},
    "engine": {"potpie-context-engine": "", "potpie-parsing": ""},
    "full": {"potpie": "all", "potpie-context-engine": "all", "potpie-parsing": ""},
    "engine-full": {"potpie-context-engine": "all", "potpie-parsing": ""},
    "native": {
        "potpie": "auth,telemetry",
        "potpie-context-engine": "",
        "potpie-parsing": "",
    },
    "parsing": {"potpie-parsing": ""},
    "integrations": {"potpie-integrations": ""},
}
MODULES = {
    "potpie": "potpie",
    "potpie-context-engine": "potpie_context_engine",
    "potpie-parsing": "potpie_parsing",
    "potpie-integrations": "integrations",
}


def install_targets(artifacts: list[dict], profile: str, python: str, target: str):
    selected = {
        package: select_wheel(artifacts, package, python, target)
        for package in PROFILES[profile]
    }
    if "potpie" in selected:
        require_product_pair(selected["potpie"], selected["potpie-context-engine"])
    requirements = []
    for package, artifact in selected.items():
        extra = PROFILES[profile].get(package, "")
        requirements.append(str(artifact["file"]) + (f"[{extra}]" if extra else ""))
    return selected, requirements


def check_installation(selected: dict[str, dict], *, profile: str) -> None:
    expected = {
        package: {"version": artifact["version"], "module": MODULES.get(package)}
        for package, artifact in selected.items()
    }
    # -I ignores the checkout, PYTHONPATH and user site-packages. The script
    # checks both installed versions and the actual origin of imported code.
    code = """
import importlib, importlib.metadata, importlib.util, json, pathlib, sys, sysconfig
expected, profile = json.loads(sys.argv[1]), sys.argv[2]
sites = {pathlib.Path(sysconfig.get_path(key)).resolve() for key in ('purelib', 'platlib')}
for package, row in expected.items():
    actual = importlib.metadata.version(package)
    if actual != row['version']:
        raise RuntimeError(f'{package}: expected {row["version"]}, installed {actual}')
    if row['module']:
        module = importlib.import_module(row['module'])
        origin = pathlib.Path(module.__file__).resolve()
        if not any(origin.is_relative_to(site) for site in sites):
            raise RuntimeError(f'Source import rather than installed artifact: {origin}')
        print(f'{package}=={actual}: {origin}')
if profile in ('engine', 'engine-full') and importlib.util.find_spec('potpie') is not None:
    raise RuntimeError('The independent engine installation unexpectedly requires the root package')
if profile in ('base', 'engine', 'parsing'):
    if importlib.util.find_spec('onnxruntime') is not None:
        raise RuntimeError('onnxruntime reached a base installation')
if profile in ('base', 'engine', 'parsing', 'full', 'engine-full'):
    # Only the embeddings-torch extra installs torch, and no profile asks for it.
    for name in ('torch', 'sentence_transformers', 'transformers'):
        if importlib.util.find_spec(name) is not None:
            raise RuntimeError(f'{name} reached an installation without embeddings-torch')
if 'potpie-parsing' in expected:
    import potpie_parsing
    if not {'markdown', 'text'} <= set(potpie_parsing.document_formats()):
        raise RuntimeError('The parser wheel does not expose the built-in document formats')
    for package in ('potpie', 'potpie-context-engine'):
        if package in expected:
            requirements = importlib.metadata.requires(package) or []
            if not any(row.startswith('potpie-parsing') and ';' not in row for row in requirements):
                raise RuntimeError(f'{package} must require potpie-parsing in a standard install')
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, json.dumps(expected), profile], check=True
    )


def check_product_contents(artifact: dict) -> None:
    with ZipFile(artifact["file"]) as archive:
        names = archive.namelist()
    ui = "potpie/daemon/http/ui/frontend/"
    if f"{ui}dist/index.html" not in names:
        raise ValueError("The root wheel is missing its compiled graph explorer")
    if any("/tests/" in name or "node_modules" in name for name in names):
        raise ValueError("The root wheel includes tests or node_modules")
    if any(name.startswith(ui) and not name.startswith(ui + "dist/") for name in names):
        raise ValueError("The root wheel includes frontend build inputs")
    if any(name.startswith("potpie/context-engine/") for name in names):
        raise ValueError("The root wheel includes the engine source project")


def _json_cli(executable: Path, cwd: Path, env: dict, *args: str) -> dict:
    result = subprocess.run(
        [str(executable), "--json", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    value = json.loads(result.stdout)
    if value.get("ok") is False:
        raise RuntimeError(f"CLI {' '.join(args)} failed: {value}")
    detail = value.get("result", value)
    if not isinstance(detail, dict):
        raise ValueError(f"CLI {' '.join(args)} returned no structured result: {value}")
    return detail


def _document_journeys(executable: Path, repo: Path, env: dict, work: Path) -> None:
    fixtures = Path(__file__).resolve().parents[1] / "potpie/parsing/tests/fixtures"
    (work / "plain.txt").write_text("The plain text equipment guide.", encoding="utf-8")
    (work / "guide.html").write_text(
        "<article><h1>Guide</h1><p>Check the lights.</p></article>", encoding="utf-8"
    )
    (work / "parts.csv").write_bytes(b"Name,Count\r\rbrackets,5\r")
    (work / "parts.tsv").write_bytes(b"Name\tCount\r\rfasteners\t7\r")
    (work / "events.jsonl").write_text(
        '{"event":"checkpointzebra"}\n'
        + "".join(
            json.dumps({"id": i, "event": "other " * 40}) + "\n" for i in range(50)
        )
        + json.dumps(
            {"text": "é " * 1989 + "uninterruptedidentifier" + " z" * 1400},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    cases = (
        ("text", work / "plain.txt", "equipment"),
        ("html", work / "guide.html", "lights"),
        ("csv", work / "parts.csv", "brackets"),
        ("tsv", work / "parts.tsv", "fasteners"),
        ("jsonl", work / "events.jsonl", "checkpointzebra"),
        ("pdf", fixtures / "digital.pdf", "recovery"),
        ("docx", fixtures / "office.docx", "handoff"),
        ("pptx", fixtures / "handmade-links.pptx", "content"),
        ("xlsx", fixtures / "sparse.xlsx", "bolts"),
        ("epub", fixtures / "book.epub", "nested"),
        ("odt", fixtures / "text.odt", "bookmark"),
        ("ods", fixtures / "sheet.ods", "ten-millionths"),
        ("odp", fixtures / "pres.odp", "Speaker"),
        ("doc", fixtures / "handmade-blockstyle.doc", "quotation"),
        ("ppt", fixtures / "handmade-sparsenotes.ppt", "Notes"),
        ("xls", fixtures / "sheet.xls", "dollars"),
        ("xlsb", fixtures / "handmade-sheet.xlsb", "merge"),
        ("rtf", fixtures / "text.rtf", "NotBold"),
    )
    for kind, source, keyword in cases:
        slug = f"artifact-{kind}"
        staged = work / f"staged-{kind}"
        parsed = _json_cli(
            executable,
            repo,
            env,
            "resource",
            "parse",
            str(source),
            "--out",
            str(staged),
        )
        if parsed["source_kind"] != kind:
            raise RuntimeError(f"{source.name} was parsed as {parsed['source_kind']}")
        imported = _json_cli(
            executable, repo, env, "resource", "import", str(source), "--doc", slug
        )
        revision = imported["revision"]
        reimported = _json_cli(
            executable, repo, env, "resource", "import", str(staged), "--doc", slug
        )
        if reimported["revision"] != revision:
            raise RuntimeError(
                f"{kind} raw and staged imports produced different revisions"
            )
        hits = _json_cli(
            executable, repo, env, "search", keyword, "--include", "resources"
        )
        manifest = json.loads((staged / "meta.json").read_text(encoding="utf-8"))
        expected_citations = {
            f"potpie://res/{slug}/{section['slug']}/{chunk['seq']:04}@rev{revision}": section[
                "slug"
            ]
            for section in manifest["sections"]
            for chunk in section["chunks"]
            if keyword
            in (staged / section["slug"] / f"{chunk['seq']:04}.txt").read_text(
                encoding="utf-8"
            )
        }
        if kind == "jsonl" and (parsed["sections"] < 2 or len(expected_citations) != 1):
            raise RuntimeError("JSONL must keep each record in its own source row")
        citation = next(
            (
                item["candidate_key"]
                for item in hits["items"]
                if item["candidate_key"] in expected_citations
            ),
            None,
        )
        if citation is None:
            raise RuntimeError(
                f"{kind} could not be found by searching for {keyword!r}"
            )
        chunk = _json_cli(executable, repo, env, "resource", "get", citation)["chunks"][
            0
        ]
        if chunk["resource_id"] != citation or keyword not in chunk["text"]:
            raise RuntimeError(
                f"{kind} did not resolve by its revision-pinned citation"
            )
        if kind == "jsonl":
            term = "uninterruptedidentifier"
            matches = _json_cli(
                executable, repo, env, "search", term, "--include", "resources"
            )["items"]
            if not matches:
                raise RuntimeError("A chunk boundary split the JSONL search term")
            match = _json_cli(
                executable, repo, env, "resource", "get", matches[0]["candidate_key"]
            )["chunks"][0]
            if term not in match["text"]:
                raise RuntimeError(
                    "The JSONL search result did not contain the complete term"
                )
        if kind == "pdf" and chunk.get("page") != 1:
            raise RuntimeError(f"PDF page citation was lost: {chunk}")
        if kind in {"pptx", "csv", "tsv", "jsonl", "xlsx"}:
            section = expected_citations[citation]
            listed = _json_cli(
                executable,
                repo,
                env,
                "resource",
                "list",
                "--doc",
                slug,
                "--section",
                section,
            )
            reference = next(
                row
                for row in listed["sections"][0]["chunks"]
                if row["resource_id"] == citation
            )
            label = reference["label"]
            if kind == "pptx" and (
                not label.startswith("Slide 2 ·")
                or '<a id="slide-2"></a>' not in chunk["text"]
            ):
                raise RuntimeError(f"PPTX slide citation was lost: {reference}")
            if kind in {"csv", "tsv"} and label != f"{kind.upper()} · rows 1–3":
                raise RuntimeError(f"{kind.upper()} row citation was lost: {reference}")
            if kind == "jsonl" and not label.startswith("JSONL · rows 1–"):
                raise RuntimeError(f"JSONL row citation was lost: {reference}")
            if kind == "xlsx" and "row" not in label.lower():
                raise RuntimeError(f"XLSX row citation was lost: {reference}")
        _json_cli(executable, repo, env, "resource", "rm", slug, "--confirm")
        hits = _json_cli(
            executable, repo, env, "search", keyword, "--include", "resources"
        )
        if hits["items"]:
            raise RuntimeError(f"{kind} remained searchable after deletion")
        print(f"{kind}: raw and staged import, search, pinned read, and removal passed")


def product_journey(target: str) -> None:
    executable = Path(sys.executable).parent / (
        "potpie.exe" if sys.platform == "win32" else "potpie"
    )
    with tempfile.TemporaryDirectory(prefix="potpie-artifact-") as temporary:
        work = Path(temporary)
        repo = work / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--shared",
                "--no-checkout",
                str(Path(__file__).resolve().parents[1]),
                str(repo),
            ],
            check=True,
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PATH"] = (
            str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        )
        env.update(
            CONTEXT_ENGINE_HOME=str(work / "home"),
            POTPIE_HARNESS_HOME=str(work / "harness"),
            XDG_CONFIG_HOME=str(work / "config"),
            POTPIE_TELEMETRY_DISABLED="1",
            CONTEXT_ENGINE_EMBEDDER="hashing",
            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
            _TYPER_FORCE_DISABLE_TERMINAL="1",
        )
        backend = "ladybug" if target.startswith("windows-") else "falkordb_lite"
        _json_cli(
            executable,
            repo,
            {**env, "CONTEXT_ENGINE_HOST_MODE": "in_process"},
            "setup",
            "--repo",
            ".",
            "--pot",
            "artifact-smoke",
            "--agent",
            "claude",
            "--backend",
            backend,
            "--yes",
            "--in-process",
        )
        mutation = work / "mutation.json"
        mutation.write_text(
            json.dumps(
                {
                    "operations": [
                        {
                            "op": "link_entities",
                            "subgraph": "infra_topology",
                            "subject": {
                                "key": "service:artifact-web",
                                "type": "Service",
                            },
                            "predicate": "DEPENDS_ON",
                            "object": {
                                "key": "service:artifact-api",
                                "type": "Service",
                            },
                            "truth": "source_observation",
                            "description": "artifact web depends on artifact api",
                            "evidence": [
                                {
                                    "source_ref": "test:installed-artifacts",
                                    "authority": "repository_metadata",
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        try:
            _json_cli(executable, repo, env, "daemon", "start")
            proposal = _json_cli(
                executable, repo, env, "graph", "propose", "--file", str(mutation)
            )
            committed = _json_cli(
                executable,
                repo,
                env,
                "graph",
                "commit",
                proposal["plan_id"],
                "--verify",
            )
            if committed.get("status") != "committed":
                raise RuntimeError(f"Artifact mutation was not committed: {committed}")
            result = _json_cli(
                executable,
                repo,
                env,
                "graph",
                "read",
                "--subgraph",
                "infra_topology",
                "--view",
                "service_neighborhood",
                "--scope",
                "service:artifact-web",
            )
            if not result.get("items"):
                raise RuntimeError(
                    "The installed daemon could not read its committed graph data"
                )
            document = work / "handbook.md"
            document.write_text(
                "# Runbook\n\nRotate the quartzrelay key.\n", encoding="utf-8"
            )
            staged = work / "staged"
            _json_cli(
                executable,
                repo,
                env,
                "resource",
                "parse",
                str(document),
                "--out",
                str(staged),
            )
            imported = _json_cli(
                executable,
                repo,
                env,
                "resource",
                "import",
                str(document),
                "--doc",
                "handbook",
            )
            revision = imported["revision"]
            reimported = _json_cli(
                executable,
                repo,
                env,
                "resource",
                "import",
                str(staged),
                "--doc",
                "handbook",
            )
            if reimported["revision"] != revision:
                raise RuntimeError(
                    "Raw and staged imports produced different revisions"
                )
            hits = _json_cli(
                executable, repo, env, "search", "quartzrelay", "--include", "resources"
            )
            if not hits.get("items"):
                raise RuntimeError(
                    "The staged document is missing from resource search"
                )
            citation = f"potpie://res/handbook/runbook/0000@rev{revision}"
            chunk = _json_cli(executable, repo, env, "resource", "get", citation)
            if not any(
                row["resource_id"] == citation and "quartzrelay" in row["text"]
                for row in chunk["chunks"]
            ):
                raise RuntimeError(
                    "The imported text did not resolve by its revision-pinned citation"
                )
            _json_cli(executable, repo, env, "resource", "rm", "handbook", "--confirm")
            _document_journeys(executable, repo, env, work)
        finally:
            subprocess.run(
                [str(executable), "daemon", "stop"],
                cwd=repo,
                env=env,
                check=False,
                timeout=30,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--install-only", action="store_true")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run artifact acceptance inside a clean virtual environment")
    operating_system = {"win32": "windows", "darwin": "macos"}.get(
        sys.platform, sys.platform
    )
    architecture = platform.machine().lower()
    if operating_system == "windows" and architecture == "x86_64":
        architecture = "amd64"
    elif operating_system == "linux" and architecture == "arm64":
        architecture = "aarch64"
    if args.target != f"{operating_system}-{architecture}":
        raise ValueError(
            f"Expected native {args.target}, found {operating_system}-{architecture}"
        )
    artifacts = load_artifacts(args.artifacts, args.commit)
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    selected, requirements = install_targets(
        artifacts, args.profile, python, args.target
    )
    binary_only = ["--only-binary=:all:"] if args.profile in {"base", "engine"} else []
    # --no-config keeps the checkout's [tool.uv] overrides out of the install.
    pip = ["uv", "pip"]
    subprocess.run(
        pip
        + ["install", "--no-config", "--python", sys.executable]
        + ["--torch-backend=cpu"]
        + binary_only
        + requirements,
        check=True,
    )
    subprocess.run(
        pip + ["check", "--no-config", "--python", sys.executable], check=True
    )
    with tempfile.TemporaryDirectory(prefix="potpie-install-origin-") as temporary:
        previous = Path.cwd()
        try:
            os.chdir(temporary)
            check_installation(selected, profile=args.profile)
        finally:
            os.chdir(previous)
    if "potpie" in selected:
        check_product_contents(selected["potpie"])
        if not args.install_only:
            product_journey(args.target)


if __name__ == "__main__":
    main()
