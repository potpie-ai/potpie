#!/bin/sh
# Installs the native `potpie` and `potpie-daemon` on Linux and macOS.
#
#   curl -fsSL https://github.com/potpie-ai/potpie/releases/latest/download/install.sh | sh
#
# POTPIE_VERSION      a release such as 2.2.0. Default: the newest one.
# POTPIE_INSTALL_DIR  Default: ~/.local/share/potpie. Each release has a folder.
# POTPIE_ARCHIVE      an archive on this machine, instead of a download.
#
# An older `potpie` from uv or pip stays where it is, because `potpie setup`
# can need it to read an old graph.
set -eu

say() { printf '%s\n' "$*" >&2; }
stop() { say "error: $*"; exit 1; }

case "$(uname -s)" in
Linux) system=linux ;;
Darwin) system=macos ;;
*) stop "this script installs on Linux and macOS. On Windows, use install.ps1" ;;
esac
case "$(uname -m)" in
x86_64 | amd64) machine=x86_64 ;;
arm64 | aarch64) machine=aarch64 ;;
*) stop "there is no release for $(uname -m)" ;;
esac
# A shell under Rosetta says x86_64 on a Mac with Apple silicon.
if [ "$system" = macos ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
    machine=aarch64
fi
name="potpie-$system-$machine.tar.gz"

root="${POTPIE_INSTALL_DIR:-$HOME/.local/share/potpie}"
mkdir -p "$root"
# The links need a path that is right from every folder.
root="$(cd "$root" && pwd)"
work="$(mktemp -d "$root/.install.XXXXXX")"
target=''
is_placed=''
is_done=''
: >"$work/links"

# Without a finished installation, everything goes back to what it was.
finish() {
    status=$?
    trap - EXIT
    if [ -z "$is_done" ] && [ -n "$target" ]; then
        while read -r kind place; do
            case "$kind" in
            new) rm -f "$place" ;;
            *) mv -f "$work/$kind.before" "$place" || status=1 ;;
            esac
        done <"$work/links"
        # Before that, the folder is the release from before.
        if [ -e "$work/old" ] || [ -n "$is_placed" ]; then
            rm -rf "$target"
        fi
        if [ -e "$work/old" ] && ! mv "$work/old" "$target"; then
            say "error: the release from before is in $work/old. Move it to $target"
            exit 1
        fi
        say "nothing changed"
    fi
    rm -rf "$work"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' HUP INT TERM

if [ -n "${POTPIE_ARCHIVE:-}" ]; then
    cp "$POTPIE_ARCHIVE" "$work/$name"
else
    releases=https://github.com/potpie-ai/potpie/releases
    if [ -n "${POTPIE_VERSION:-}" ]; then
        from="$releases/download/potpie-v$POTPIE_VERSION"
    else
        from="$releases/latest/download"
    fi
    say "downloading $from/$name"
    curl -fsSL --proto '=https' "$from/$name" -o "$work/$name"
    curl -fsSL --proto '=https' "$from/SHA256SUMS" -o "$work/SHA256SUMS"
    wanted="$(awk -v name="$name" '$2 == name { print $1 }' "$work/SHA256SUMS")"
    if command -v sha256sum >/dev/null 2>&1; then
        found="$(sha256sum "$work/$name")"
    else
        found="$(shasum -a 256 "$work/$name")"
    fi
    [ -n "$wanted" ] && [ "$wanted" = "${found%% *}" ] ||
        stop "$name does not have the SHA-256 of its release"
fi

mkdir "$work/new"
tar -xzf "$work/$name" -C "$work/new"
# Prints the version of the programs in a folder, if both work.
check() {
    one="$("$1/potpie" --version)" && other="$("$1/potpie-daemon" --version)" || return 1
    [ -n "${one##* }" ] && [ "${one##* }" = "${other##* }" ] && printf '%s' "${one##* }"
}
version="$(check "$work/new")" ||
    stop "potpie and potpie-daemon of this archive do not run on this machine, or differ"
[ -f "$work/new/ui/index.html" ] || stop "the archive has no pages of the graph explorer"
target="$root/$version"
if [ -e "$target" ]; then
    mv "$target" "$work/old"
fi
is_placed=1
mv "$work/new" "$target"

# A link that this script made, or a free name.
is_free() { [ ! -e "$1" ] && [ ! -L "$1" ] || case "$(readlink "$1" || true)" in "$root"/*) true ;; *) false ;; esac }
count=0
link() {
    count=$((count + 1))
    ln -s "$target/$1" "$work/$1.link"
    if [ -L "$2/$1" ]; then
        ln -s "$(readlink "$2/$1")" "$work/$count.before"
        printf '%s %s\n' "$count" "$2/$1" >>"$work/links"
    else
        printf 'new %s\n' "$2/$1" >>"$work/links"
    fi
    mv -f "$work/$1.link" "$2/$1"
}
mkdir -p "$root/bin" "$HOME/.local/bin"
link potpie "$root/bin"
link potpie-daemon "$root/bin"
folder="$root/bin"
if is_free "$HOME/.local/bin/potpie" && is_free "$HOME/.local/bin/potpie-daemon"; then
    link potpie "$HOME/.local/bin"
    link potpie-daemon "$HOME/.local/bin"
    folder="$HOME/.local/bin"
else
    say "$HOME/.local/bin has another potpie, which stays. Its data is upgraded by"
    say "  $folder/potpie setup"
    say "Then remove the old one, such as with 'uv tool uninstall potpie', and run this script again."
fi
[ "$(check "$folder")" = "$version" ] || stop "the programs in $folder do not run"
is_done=1
say "installed potpie $version in $target"
case ":$PATH:" in
*":$folder:"*) ;;
*) say "put $folder first on PATH, or start $folder/potpie" ;;
esac
