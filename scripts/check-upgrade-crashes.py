"""Kill the Linux CLI at each filesystem boundary in setup and restore, then retry."""

import json
import os
import shutil
import signal
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "crates/potpie-cli/tests/homes/2.1.0"
CLI = ROOT / "target/debug/potpie"
# ARM64 has only the *at variants of several calls. Trace the thread that
# changes the home, not Tokio's worker threads (injection counts per thread).
CALLS = (
    "?rename,renameat,renameat2,?mkdir,mkdirat,?rmdir,?unlink,unlinkat,?link,linkat,"
    "?symlink,symlinkat,"
    "openat,write,writev,pwrite64,pwritev,ftruncate,copy_file_range,fsync,fdatasync,msync"
)


def boundaries(trace):
    counts = Counter()
    for line in trace.read_text().splitlines():
        call = line.partition("(")[0]
        counts[call] += 1
        if call == "openat" and "O_CREAT" not in line and "O_TRUNC" not in line:
            continue
        if " = -1 " not in line and "(" in line:
            yield f"{call}:when={counts[call]}:error=EIO:signal=SIGKILL", line


def check(work, restoring):
    home = work / "home"
    trace = work / "trace"
    setup = [CLI, "--json", "--home", home, "setup"]
    restore = [*setup, "--restore-backup"]
    upgrade = [
        *setup,
        "--in-process",
        "--embeddings",
        "local",
        "--agent",
        "default",
        "--repo",
        work,
    ]
    command = restore if restoring else upgrade
    env = {"HOME": str(work), "PATH": os.defpath}

    def syncs_backups(line):
        return line.startswith("fsync(") and f"<{home / 'backups'}>" in line

    def run(args, *, kill=False):
        result = subprocess.run(
            args, cwd=work, env=env, capture_output=True, timeout=60
        )
        if kill:
            assert result.returncode == -signal.SIGKILL, result
        elif result.returncode:
            raise RuntimeError(result)

    # Discover the actual sequence for this architecture and binary. Use a
    # fresh copy at every cut so a previous recovery cannot hide a failure.
    start = work / "original"
    shutil.copytree(OLD, start)
    target = (start / "graph.json").rename(work / "old.json")
    (start / "graph.json").symlink_to("../old.json")
    if restoring:
        shutil.copytree(start, home, symlinks=True)
        run(upgrade)
        start = home.rename(work / "upgraded")
    prefix = ["strace", "-qq", "-o", trace, "-e", f"trace={CALLS}"]
    shutil.copytree(start, home, symlinks=True)
    run([*prefix, "-y", *command])
    cuts = list(boundaries(trace))
    if not restoring:
        assert any(call.startswith("symlink") for call, _ in cuts)
        assert any(syncs_backups(line) for _, line in cuts)
    for required in ("rename", "write", "fsync"):
        assert any(call.startswith(required) for call, _ in cuts), required
    for cut, line in cuts:
        shutil.rmtree(home)
        shutil.copytree(start, home, symlinks=True)
        try:
            run([*prefix, "-e", f"inject={cut}", *command], kill=True)
            if not restoring:
                if syncs_backups(line):
                    # The rename is visible, but the interrupted sync never ran.
                    run([*prefix, "-y", *upgrade])
                    assert any(syncs_backups(retry) for _, retry in boundaries(trace))
                else:
                    run(upgrade)
                marker = json.loads((home / "format.json").read_text())
                assert marker["upgrade"]["late"] == []
                assert list((home / "backups").iterdir()) == [
                    home / "backups" / marker["upgrade"]["backup"]
                ]
            # A kill after the last marker rename already restored the home.
            if json.loads((home / "format.json").read_text())["format"] != 3:
                run(restore)
            assert (home / "graph.json").is_symlink()
            assert (home / "graph.json").samefile(target)
            for path in OLD.rglob("*"):
                if path.is_file():
                    assert (
                        home / path.relative_to(OLD)
                    ).read_bytes() == path.read_bytes(), path
            for name in (
                "context_graph",
                "ladybug.db",
                "graph_plans.json",
                "graph_plans.sqlite",
            ):
                assert not (home / name).exists(), name
            run(upgrade)
        except Exception as error:
            raise RuntimeError(f"{command}: killed at {cut} ({line})") from error
    print(f"{'restore' if restoring else 'upgrade'}: recovered at {len(cuts)} cuts")


if __name__ == "__main__":
    for restore_first in (False, True):
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder), restore_first)
