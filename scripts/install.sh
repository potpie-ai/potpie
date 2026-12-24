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
work="$(mktemp -d "$root/.install.XXXXXX")"
trap 'rm -rf "$work"' EXIT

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
version="$("$work/new/potpie" --version)" || stop "the programs do not run on this machine"
version="${version##* }"
target="$root/$version"
if [ -e "$target" ]; then
    mv "$target" "$work/old"
fi
mv "$work/new" "$target"

# A link that this script made, or a free name.
is_free() { [ ! -e "$1" ] && [ ! -L "$1" ] || case "$(readlink "$1" || true)" in "$root"/*) true ;; *) false ;; esac }
link() {
    ln -s "$target/$1" "$work/$1.link"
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
say "installed potpie $version in $target"
case ":$PATH:" in
*":$folder:"*) ;;
*) say "put $folder first on PATH, or start $folder/potpie" ;;
esac
