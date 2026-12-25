#!/bin/bash
# Builds and signs "Reachy Pet.app" and puts it, with the reachy-pet command, in place.
#
#   build-app.sh [folder for the app]   default: ~/Applications
#
# macOS remembers the camera and microphone permission by the app's signature. The
# certificate and the bundle id must therefore stay the same from build to build; an
# ad-hoc signature would ask again after every build. Set REACHY_PET_SIGN_AS to a
# certificate's name or hash to choose one; the default is the first Apple Development one.
set -euo pipefail
cd "$(dirname "$0")"

SIGN_AS=${REACHY_PET_SIGN_AS:-$(security find-identity -v -p codesigning | awk '/Apple Development/ {print $2; exit}')}
[ -n "$SIGN_AS" ] || { echo "No Apple Development certificate was found." >&2; exit 1; }
FOLDER=${1:-$HOME/Applications}
APP="$FOLDER/Reachy Pet.app"

swift build -c release
BUILT=$(swift build -c release --show-bin-path)
STAGED=$(mktemp -d)/"Reachy Pet.app"
mkdir -p "$STAGED/Contents/MacOS" "$STAGED/Contents/Resources" "$FOLDER"
cp "$BUILT/ReachyPet" "$STAGED/Contents/MacOS/"
cp Info.plist "$STAGED/Contents/"
cp run-pet.sh reachy-pet "$STAGED/Contents/Resources/"
codesign --force --sign "$SIGN_AS" "$STAGED"
codesign --verify --strict "$STAGED"

if pgrep -xq ReachyPet; then
  echo "Reachy Pet is open. Quit it first, then run this again." >&2
  exit 1
fi
rm -rf "$APP"
mv "$STAGED" "$APP"
mkdir -p "$HOME/.reachy-pet"
chmod 700 "$HOME/.reachy-pet"
ln -sf "$APP/Contents/Resources/reachy-pet" "$HOME/.reachy-pet/reachy-pet"
echo "Installed $APP"
