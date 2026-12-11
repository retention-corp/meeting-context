#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_NAME="${1:-MeetingContext}"
APP_OUT_DIR="${APP_OUT_DIR:-/Applications}"
APP_PATH="${APP_OUT_DIR%/}/${APP_NAME}.app"
BUNDLE_ID="${2:-io.github.meeting-context.app}"

mkdir -p "$APP_OUT_DIR"
rm -rf "$APP_PATH"
mkdir -p "$APP_PATH/Contents/MacOS" "$APP_PATH/Contents/Resources"

cat > "$APP_PATH/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleLocalizations</key>
    <array>
        <string>en</string>
        <string>ko</string>
    </array>
    <key>CFBundleExecutable</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Microphone access is required to record meeting audio, run local speaker diarization, and share live meeting context with local AI agents.</string>
</dict>
</plist>
PLIST

swiftc -O \
  -framework AppKit \
  -framework AVFoundation \
  "$SRC_DIR/MeetingContextApp.swift" \
  -o "$APP_PATH/Contents/MacOS/${APP_NAME}"

codesign --force --deep --sign - "$APP_PATH"
echo "Built and signed: $APP_PATH"
