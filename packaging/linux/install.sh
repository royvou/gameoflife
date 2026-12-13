#!/bin/sh
# Installs Game of Life for the current user (or system-wide with
# PREFIX=/usr/local and sudo): the binary, desktop entry, icons and metainfo.
#
#   packaging/linux/install.sh          (from a release archive, or
#                                       after cargo build --profile dist)
set -eu

APP_ID=io.github.royvou.gameoflife
PREFIX=${PREFIX:-"$HOME/.local"}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
# A release archive has the binary at its root; a checkout has a dist build.
if [ -z "${BIN:-}" ]; then
    if [ -x "$ROOT/gameoflife" ]; then
        BIN="$ROOT/gameoflife"
    else
        BIN="$ROOT/target/dist/gameoflife"
    fi
fi

if [ ! -x "$BIN" ]; then
    echo "No binary at $BIN; build it with: cargo build --profile dist" >&2
    exit 1
fi

install -Dm755 "$BIN" "$PREFIX/bin/gameoflife"
install -Dm644 "$ROOT/packaging/linux/$APP_ID.desktop" \
    "$PREFIX/share/applications/$APP_ID.desktop"
install -Dm644 "$ROOT/packaging/linux/$APP_ID.metainfo.xml" \
    "$PREFIX/share/metainfo/$APP_ID.metainfo.xml"
install -Dm644 "$ROOT/assets/icon.svg" \
    "$PREFIX/share/icons/hicolor/scalable/apps/$APP_ID.svg"
for size in 16 24 32 48 64 128 256 512; do
    install -Dm644 "$ROOT/assets/icons/icon-$size.png" \
        "$PREFIX/share/icons/hicolor/${size}x${size}/apps/$APP_ID.png"
done

# Refresh caches where the tools exist; harmless if they don't.
command -v update-desktop-database >/dev/null &&
    update-desktop-database "$PREFIX/share/applications" || true
command -v gtk-update-icon-cache >/dev/null &&
    gtk-update-icon-cache -q -t "$PREFIX/share/icons/hicolor" || true

echo "Installed to $PREFIX (make sure $PREFIX/bin is on your PATH)."
