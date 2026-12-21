#!/usr/bin/env bash
# Build the devDebug APK, install it, and launch it on the connected device.
set -euo pipefail
cd "$(dirname "$0")"
adb devices | grep -q $'\tdevice$' || { echo "No connected ADB device found."; exit 1; }
./gradlew :app:installDevDebug
adb shell am start -n io.skipday.yue2/.MainActivity
