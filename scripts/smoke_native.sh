#!/usr/bin/env bash
# Installs an archive of the native programs in an empty home and uses it as a
# new user does. Argument: the archive. It downloads the embedding model.
# EXPECT_UI_URL and EXPECT_API_URL are the addresses that the build was given.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="$(mktemp -d)"
export HOME="$work/user" USERPROFILE="$work/user" POTPIE_KEEP_PATH=1
export POTPIE_INSTALL_DIR="$work/potpie"
# Nothing of the person or the runner that starts this.
unset CONTEXT_ENGINE_HOME CONTEXT_ENGINE_EMBEDDER ORT_DYLIB_PATH XDG_CONFIG_HOME
unset POTPIE_UI_URL POTPIE_API_URL
# A release build reports to Potpie, and a smoke run is no user.
export POTPIE_TELEMETRY_DISABLED=1
mkdir -p "$HOME" "$work/repo"

command -v curl >/dev/null || { echo "this test needs curl" >&2; exit 1; }

if [[ "$archive" == *.zip ]]; then
    export USERPROFILE="$(cygpath -w "$HOME")"
    export POTPIE_INSTALL_DIR="$(cygpath -w "$POTPIE_INSTALL_DIR")"
    install() {
        POTPIE_ARCHIVE="$(cygpath -w "$archive")" \
            pwsh -NoProfile -File "$(cygpath -w "$here/install.ps1")"
    }
else
    install() { POTPIE_ARCHIVE="$archive" sh "$here/install.sh"; }
fi
install
PATH="$work/potpie/bin:$PATH"
potpie --version
potpie-daemon --version
trap 'potpie daemon stop || true; tail -50 "${old:-$HOME/.potpie}/logs/potpied.log" || true' ERR

cd "$work/repo"
git init -q
git remote add origin https://github.com/acme/widget.git

expect() { grep -qiF -- "$1" || { echo "'$1' is missing from: $2" >&2; return 1; }; }
record() { potpie record --type decision --summary "$1" --detail "rationale=$1" >/dev/null; }

echo "--- the addresses of Potpie"
said="$(POTPIE_AUTH_TIMEOUT_SECONDS=1 potpie login 2>&1 </dev/null || true)"
if [ -n "${EXPECT_UI_URL:-}" ]; then
    expect "Sign in at ${EXPECT_UI_URL%/}/sign-in?" "$said" <<<"$said"
else
    expect 'does not know the address' "$said" <<<"$said"
fi
# A sign-out would send this key to the real server.
said="$(potpie login --api-key sk-smoke 2>&1 || true)"
accounts="$HOME/.config/potpie"
if [ -n "${EXPECT_API_URL:-}" ]; then
    expect "\"api_base_url\": \"${EXPECT_API_URL%/}\"" "$said" <"$accounts/credentials.json"
else
    expect 'does not know which server' "$said" <<<"$said"
fi
rm -rf "$accounts"

echo "--- the built-in embedder"
potpie telemetry disable >/dev/null
potpie setup --embeddings local --agent claude
test -f "$HOME/.claude/skills/potpie-cli/SKILL.md" || {
    echo "setup installed no skill" >&2
    ls -R "$HOME/.claude" >&2 || true
    exit 1
}
record 'Keep invoices in Postgres because they need transactions'
record 'Retry a failed job three times with a growing delay'
record 'Ship the mobile app every second Thursday'
found="$(potpie --json search 'invoices in Postgres')"
expect 'Keep invoices' "$found" <<<"$found"

echo "--- the model"
potpie setup --embeddings onnx --agent default
potpie daemon restart >/dev/null
# None of these words is in the answer.
for _ in $(seq 40); do
    found="$(potpie search 'attempt broken background work again' | head -1)"
    [[ "$found" == *'Retry a failed job'* ]] && break
    sleep 0.5
done
expect 'Retry a failed job' "$found" <<<"$found"

echo "--- the explorer"
url="$(potpie --json ui --no-open | sed -n 's/.*"\(http[^"]*\)".*/\1/p' | head -1)"
page="$(curl -fsSL -c "$work/cookies" -b "$work/cookies" "$url")"
expect '/assets/' "$page" <<<"$page"
api="${url%%/ui\?*}/ui/api"
found="$(curl -fsS -b "$work/cookies" "$api/search?q=invoices")"
expect 'Keep invoices' "$found" <<<"$found"
if curl -fsS "$api/pots" >/dev/null 2>&1; then
    echo "the explorer answers someone who did not sign in" >&2
    exit 1
fi

echo "--- installing again keeps the data"
potpie daemon stop
install
found="$(potpie --json search 'invoices in Postgres')"
expect 'Keep invoices' "$found" <<<"$found"
potpie daemon stop

echo "--- a home in format 4"
old="$work/format-4"
cp -R "$here/../crates/potpie-cli/tests/homes/2.2.0" "$old"
export CONTEXT_ENGINE_HOME="$old"
if [[ "$archive" == *.zip ]]; then CONTEXT_ENGINE_HOME="$(cygpath -w "$old")"; fi
said="$(potpie setup --embeddings local --agent default 2>&1)" || { echo "$said" >&2; false; }
expect 'upgraded from format 4 to 5: 2 pots, 5 entities, 4 claims, 5 plans, 1 inbox items and 1 documents' "$said" <<<"$said"
expect '"format": 5' "$(cat "$old/format.json")" <"$old/format.json"
for left in stores.partial stores.replaced; do
    if [ -e "$old/$left" ]; then
        echo "the upgrade left $left" >&2
        ls -R "$old/$left" >&2
        false
    fi
done
# Setup makes the pot 'default' the active one, and the data is in 'first'.
found="$(potpie --json search --pot first 'what does web call to pay')"
expect 'service:billing' "$found" <<<"$found"
found="$(potpie --json status --pot first)"
expect '"claims":4,"entities":5' "$found" <<<"$found"
found="$(potpie --json graph inbox list --pot first)"
expect 'Look at the retries of billing' "$found" <<<"$found"
runbook=potpie://res/runbook/runbook/0000
found="$(potpie --json resource get --pot first "$runbook@rev1" "$runbook@rev2")"
expect 'after a deploy."' "$found" <<<"$found"
expect 'after a deploy.\nScale it to three."' "$found" <<<"$found"
potpie daemon stop
# Windows keeps the files of a daemon that is still ending.
rm -rf "$work" || true
echo "ok"
