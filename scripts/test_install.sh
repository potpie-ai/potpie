#!/bin/sh
# Tests install.sh with programs that only print a version. It needs no network
# and changes nothing outside of a temporary folder.
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/user"
cd "$work"
fail() { echo "failed: $*" >&2; exit 1; }

# archive <name> <version of potpie> <version of potpie-daemon, or ->
archive() {
    mkdir -p "$1/ui"
    echo page >"$1/ui/index.html"
    echo "$1" >"$1/mark"
    printf '#!/bin/sh\necho potpie %s\n' "$2" >"$1/potpie"
    [ "$3" = - ] || printf '#!/bin/sh\necho potpie-daemon %s\n' "$3" >"$1/potpie-daemon"
    chmod 755 "$1"/potpie*
    tar -czf "$1.tar.gz" -C "$1" .
}
# install <archive> [variable=value ...]
install() {
    from="$work/$1.tar.gz"
    shift
    env HOME="$work/user" POTPIE_ARCHIVE="$from" "$@" sh "$here/install.sh" 2>"$work/said"
}
# runs <folder> <version> <archive>
runs() {
    [ "$("$1/potpie" --version)" = "potpie $2" ] || return 1
    [ "$("$1/potpie-daemon" --version)" = "potpie-daemon $2" ] || return 1
    [ "$(cat "$(dirname "$(readlink "$1/potpie")")/mark")" = "$3" ]
}
bin="$work/user/.local/bin"
releases="$work/user/.local/share/potpie"

archive first 1.0.0 1.0.0
archive again 1.0.0 1.0.0
archive next 1.1.0 1.1.0
archive alone 1.2.0 -
archive mixed 1.2.0 1.1.0

install first || fail "a first installation: $(cat said)"
runs "$bin" 1.0.0 first || fail "the first installation does not run"

for wrong in alone mixed; do
    if install "$wrong"; then fail "$wrong was installed"; fi
    runs "$bin" 1.0.0 first || fail "$wrong broke the release from before"
done

# One `mv` after the other fails, and the release from before must still run.
mkdir fake
{
    echo '#!/bin/sh'
    echo 'read -r count <"$COUNT"'
    echo 'echo "$((count + 1))" >"$COUNT"'
    echo '[ "$count" != "$FAIL_AT" ] || exit 1'
    echo "exec '$(command -v mv)' \"\$@\""
} >fake/mv
chmod 755 fake/mv
for new in again next; do
    failures=0
    for at in 0 1 2 3 4 5; do
        echo 0 >count
        if install "$new" PATH="$work/fake:$PATH" COUNT="$work/count" FAIL_AT="$at"; then
            [ "$(cat count)" -le "$at" ] || fail "$new ignored that step $at failed"
            # It has fewer steps than that.
            break
        fi
        failures=$((failures + 1))
        runs "$bin" 1.0.0 first || fail "$new broke the release before at step $at: $(cat said)"
        [ -z "$(find "$releases" -name '.install.*')" ] || fail "$new left files at step $at"
    done
    [ "$failures" -ge 5 ] || fail "$new failed at only $failures steps"
    install first || fail "going back: $(cat said)"
done

install again || fail "$(cat said)"
runs "$bin" 1.0.0 again || fail "the same version again"
install next || fail "$(cat said)"
runs "$bin" 1.1.0 next || fail "an update"

install first POTPIE_INSTALL_DIR=custom HOME="$work/other" || fail "$(cat said)"
cd /
runs "$work/custom/bin" 1.0.0 first || fail "a relative folder has broken links"
runs "$work/other/.local/bin" 1.0.0 first || fail "a relative folder has broken links"
echo ok
