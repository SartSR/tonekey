#!/bin/bash
# Build dist/Tonekey.app and dist/Tonekey-<version>.zip, then check that the app starts.
#
#   packaging/build.sh                 local build, version like 0.1.0-local.1a2b3c4
#   packaging/build.sh pr7.1a2b3c4     snapshot, version 0.1.0-pr7.1a2b3c4
#   packaging/build.sh release         release, version 0.1.0
#
# Needs: pip install -e ".[build]". Uses .venv unless PYTHON is set.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv/bin/python}"
SUFFIX="${1:-local.$(git rev-parse --short HEAD)}"
VERSION="$("$PYTHON" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
[ "$SUFFIX" = release ] || VERSION="$VERSION-$SUFFIX"
NAME="$("$PYTHON" -c 'from llm_translator import APP_NAME; print(APP_NAME)')"

mkdir -p build
echo "$VERSION" > build/version.txt
rm -rf "dist/$NAME" "dist/$NAME.app" "dist/$NAME"-*.zip
"$PYTHON" -m PyInstaller --noconfirm --clean --log-level WARN --distpath dist --workpath build/pyinstaller packaging/app.spec
rm -rf "dist/$NAME"  # the same files as in the .app

"dist/$NAME.app/Contents/MacOS/$NAME" --self-test

ditto -c -k --keepParent "dist/$NAME.app" "dist/$NAME-$VERSION.zip"  # keeps links and the signature
echo "Built dist/$NAME.app and dist/$NAME-$VERSION.zip"
