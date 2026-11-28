#!/usr/bin/env bash
# Build, test and package the native AutoTuner on Linux (x86_64).
#
# Produces in dist/:
#   AutoTuner-<version>-linux-x86_64-Portable.tar.gz  self-contained folder
#       (Qt bundled by linuxdeploy; run ./AutoTuner or ./autotuner-cli)
#   AutoTuner-<version>-linux-x86_64-Setup.deb        installs the same bundle to
#       /opt/autotuner with a menu entry and /usr/bin/autotuner{,-cli,-inspect}
#
# Requirements: Qt 6.10 (QT_ROOT_DIR or qmake on PATH), CMake >= 3.24, Ninja,
# a C++20 compiler, dpkg-deb, ImageMagick (convert) and curl. linuxdeploy and
# its Qt plugin are downloaded into build/tools when missing.
# SKIP_TESTS=1 skips ctest.
set -euo pipefail
# On GitHub Actions a failing command becomes a visible annotation.
trap 'echo "::error title=$(basename "$0") line $LINENO::command failed (exit $?): $BASH_COMMAND"' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION="$(sed -n 's/^project(AutoTunerNative VERSION \([0-9.]*\).*/\1/p' CMakeLists.txt)"
ARCH="x86_64"
QT_ROOT_DIR="${QT_ROOT_DIR:-$(dirname "$(dirname "$(command -v qmake6 || command -v qmake)")")}"
BUILD="$ROOT/build/release"
STAGE="$ROOT/build/linux-appdir"
DIST="$ROOT/dist"
TOOLS="$ROOT/build/tools"
NAME="AutoTuner-${VERSION}-linux-${ARCH}"

echo "AutoTuner ${VERSION}, Qt from ${QT_ROOT_DIR}"

cmake --preset release -DCMAKE_PREFIX_PATH="$QT_ROOT_DIR" -DCMAKE_INSTALL_PREFIX=/usr
cmake --build --preset release
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  QT_QPA_PLATFORM=offscreen python3 "$ROOT/scripts/ci_ctest.py" release
fi

rm -rf "$STAGE" "$DIST/$NAME" && mkdir -p "$STAGE" "$DIST" "$TOOLS"
DESTDIR="$STAGE" cmake --install "$BUILD" --strip

# linuxdeploy bundles the Qt libraries, plugins (platforms, imageformats incl.
# TIFF/WebP) and sets RPATH $ORIGIN/../lib on all three executables.
fetch() {
  local url="$1" out="$2"
  [[ -x "$out" ]] || { curl -fsSL "$url" -o "$out"; chmod +x "$out"; }
}
fetch https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage \
  "$TOOLS/linuxdeploy-x86_64.AppImage"
fetch https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/continuous/linuxdeploy-plugin-qt-x86_64.AppImage \
  "$TOOLS/linuxdeploy-plugin-qt-x86_64.AppImage"

ICON_DIR="$ROOT/build/linux-icon"
mkdir -p "$ICON_DIR"
if command -v convert >/dev/null; then
  convert "$ROOT/resources/assets/AutoTuner.png" -resize 256x256 "$ICON_DIR/autotuner.png"
else # Pillow fallback
  python3 -c "import sys; from PIL import Image; Image.open(sys.argv[1]).resize((256, 256), Image.LANCZOS).save(sys.argv[2])"     "$ROOT/resources/assets/AutoTuner.png" "$ICON_DIR/autotuner.png"
fi

export APPIMAGE_EXTRACT_AND_RUN=1
export QMAKE="$QT_ROOT_DIR/bin/qmake"
# offscreen: headless use (autotuner-cli --gui falls back without a display anyway).
export EXTRA_PLATFORM_PLUGINS="libqoffscreen.so"
export LD_LIBRARY_PATH="$QT_ROOT_DIR/lib:${LD_LIBRARY_PATH:-}"
export PATH="$TOOLS:$PATH"
"$TOOLS/linuxdeploy-x86_64.AppImage" --appdir "$STAGE" \
  --executable "$STAGE/usr/bin/AutoTuner" \
  --executable "$STAGE/usr/bin/autotuner-cli" \
  --executable "$STAGE/usr/bin/autotuner-inspect" \
  --desktop-file "$ROOT/packaging/linux/autotuner.desktop" \
  --icon-file "$ICON_DIR/autotuner.png" \
  --plugin qt

# The resources must come from the bundle, not from the source tree.
for f in share/autotuner/settings share/autotuner/assets/themes share/autotuner/assets/languages share/autotuner/LICENSE.txt; do
  [[ -e "$STAGE/usr/$f" ]] || { echo "missing in bundle: usr/$f" >&2; exit 1; }
done
# Smoke test of the bundle with an empty library path (no system Qt).
env -u LD_LIBRARY_PATH QT_QPA_PLATFORM=offscreen "$STAGE/usr/bin/AutoTuner" --smoke-test
env -u LD_LIBRARY_PATH "$STAGE/usr/bin/autotuner-cli" --version

# ---- Portable: the bundle in a versioned folder with top-level launchers.
PORTABLE="$DIST/$NAME"
mkdir -p "$PORTABLE"
cp -a "$STAGE/usr" "$PORTABLE/"
ln -s usr/bin/AutoTuner "$PORTABLE/AutoTuner"
ln -s usr/bin/autotuner-cli "$PORTABLE/autotuner-cli"
ln -s usr/bin/autotuner-inspect "$PORTABLE/autotuner-inspect"
tar -C "$DIST" -czf "$DIST/${NAME}-Portable.tar.gz" "$NAME"
rm -rf "$PORTABLE"

# ---- Setup: Debian package with the bundle under /opt/autotuner.
PKG="$ROOT/build/linux-deb"
rm -rf "$PKG" && mkdir -p "$PKG/DEBIAN" "$PKG/opt/autotuner" "$PKG/usr/bin" \
  "$PKG/usr/share/applications" "$PKG/usr/share/icons/hicolor/256x256/apps"
cp -a "$STAGE/usr" "$PKG/opt/autotuner/"
ln -s /opt/autotuner/usr/bin/AutoTuner "$PKG/usr/bin/autotuner"
ln -s /opt/autotuner/usr/bin/autotuner-cli "$PKG/usr/bin/autotuner-cli"
ln -s /opt/autotuner/usr/bin/autotuner-inspect "$PKG/usr/bin/autotuner-inspect"
sed 's|^Exec=AutoTuner|Exec=/opt/autotuner/usr/bin/AutoTuner|' "$ROOT/packaging/linux/autotuner.desktop" \
  > "$PKG/usr/share/applications/autotuner.desktop"
cp "$ICON_DIR/autotuner.png" "$PKG/usr/share/icons/hicolor/256x256/apps/autotuner.png"
SIZE_KB="$(du -sk "$PKG/opt" | cut -f1)"
cat > "$PKG/DEBIAN/control" <<EOF
Package: autotuner
Version: ${VERSION}
Section: devel
Priority: optional
Architecture: amd64
Maintainer: AutoTuner C++20/Qt 6 port <https://github.com/nextscript/AutoTuner-C-20-Qt-6>
Installed-Size: ${SIZE_KB}
Depends: libc6 (>= 2.35), libgl1, libegl1, libfontconfig1, libfreetype6, libx11-6, libx11-xcb1, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-xinerama0, libxcb-xkb1, libdbus-1-3
Homepage: https://github.com/nextscript/AutoTuner-C-20-Qt-6
Description: Native llama.cpp launcher and tuner (C++20 / Qt 6)
 Finds local GGUF models, sizes context, KV cache, GPU offload, threads and
 batches for the detected hardware and launches llama-server. Includes the
 GUI (autotuner), the terminal launcher (autotuner-cli) and autotuner-inspect.
 Qt 6 is bundled under /opt/autotuner.
EOF
dpkg-deb --root-owner-group --build "$PKG" "$DIST/${NAME}-Setup.deb"

ls -l "$DIST"
