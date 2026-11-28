#!/usr/bin/env bash
# Build, test and package the native AutoTuner on macOS (universal: arm64 + x86_64).
#
# Produces in dist/:
#   AutoTuner-<version>-macos-universal-Portable.zip  AutoTuner.app (run from anywhere)
#   AutoTuner-<version>-macos-universal-Setup.dmg     disk image: drag AutoTuner.app to Applications
#
# AutoTuner.app contains the terminal tools as well:
#   AutoTuner.app/Contents/MacOS/autotuner-cli and autotuner-inspect
# The bundle is ad-hoc signed (no Developer ID): on first start use
# right-click -> Open, or `xattr -dr com.apple.quarantine AutoTuner.app`.
#
# Requirements: Qt 6.10 for macOS (QT_ROOT_DIR or qmake on PATH), CMake >= 3.24,
# Ninja, Xcode command line tools. SKIP_TESTS=1 skips ctest.
# MACOS_ARCHS overrides the architectures (default "arm64;x86_64").
set -euo pipefail
# On GitHub Actions a failing command becomes a visible annotation.
trap 'echo "::error title=$(basename "$0") line $LINENO::command failed (exit $?): $BASH_COMMAND"' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION="$(sed -n 's/^project(AutoTunerNative VERSION \([0-9.]*\).*/\1/p' CMakeLists.txt)"
QT_ROOT_DIR="${QT_ROOT_DIR:-$(dirname "$(dirname "$(command -v qmake6 || command -v qmake)")")}"
ARCHS="${MACOS_ARCHS:-arm64;x86_64}"
BUILD="$ROOT/build/release"
STAGE="$ROOT/build/macos-stage"
DIST="$ROOT/dist"
NAME="AutoTuner-${VERSION}-macos-universal"

echo "AutoTuner ${VERSION}, Qt from ${QT_ROOT_DIR}, architectures ${ARCHS}"

# Application icon (.icns) from the 1024 px PNG.
ICONSET="$ROOT/build/AutoTuner.iconset"
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$ROOT/resources/assets/AutoTuner.png" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  double=$((size * 2))
  sips -z "$double" "$double" "$ROOT/resources/assets/AutoTuner.png" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$ROOT/build/AutoTuner.icns"

cmake --preset release -DCMAKE_PREFIX_PATH="$QT_ROOT_DIR" -DCMAKE_OSX_ARCHITECTURES="$ARCHS" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 -DAUTOTUNER_MACOS_ICNS="$ROOT/build/AutoTuner.icns"
cmake --build --preset release
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  QT_QPA_PLATFORM=offscreen python3 "$ROOT/scripts/ci_ctest.py" release
fi

rm -rf "$STAGE" && mkdir -p "$STAGE" "$DIST"
cmake --install "$BUILD" --prefix "$STAGE"
APP="$STAGE/AutoTuner.app"
for f in Contents/Resources/settings Contents/Resources/assets/themes Contents/Resources/assets/languages \
         Contents/MacOS/autotuner-cli Contents/MacOS/autotuner-inspect; do
  [[ -e "$APP/$f" ]] || { echo "missing in bundle: $f" >&2; exit 1; }
done

# Qt frameworks and plugins into the bundle, for the GUI and both CLI tools.
"$QT_ROOT_DIR/bin/macdeployqt" "$APP" \
  -executable="$APP/Contents/MacOS/autotuner-cli" \
  -executable="$APP/Contents/MacOS/autotuner-inspect" \
  -always-overwrite
# macdeployqt rewrites the binaries; arm64 requires a (here ad-hoc) signature.
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

# Smoke test of the deployed bundle.
QT_QPA_PLATFORM=offscreen "$APP/Contents/MacOS/AutoTuner" --smoke-test
"$APP/Contents/MacOS/autotuner-cli" --version

rm -f "$DIST/${NAME}-Portable.zip" "$DIST/${NAME}-Setup.dmg"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$DIST/${NAME}-Portable.zip"

DMGROOT="$ROOT/build/macos-dmg"
rm -rf "$DMGROOT" && mkdir -p "$DMGROOT"
cp -R "$APP" "$DMGROOT/"
ln -s /Applications "$DMGROOT/Applications"
hdiutil create -volname "AutoTuner ${VERSION}" -srcfolder "$DMGROOT" -ov -format UDZO "$DIST/${NAME}-Setup.dmg"

ls -l "$DIST"
