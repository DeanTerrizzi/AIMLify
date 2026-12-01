#!/usr/bin/env bash
# Installs the freshly built APK on a running Android emulator, launches it and checks that the app
# started (it logs "[aimlify] ready"), that the in-app self-test ran real Python and scikit-learn, that the
# row of code keys appears above the on-screen keyboard, and that the app comes back when Android
# recreates it (a system font-size change). Saves screenshots plus the WebView console log.
set -euo pipefail
APK=android/app/build/outputs/apk/debug/app-debug.apk
LOG=mobile-shots/android-logcat.txt
mkdir -p mobile-shots
capture() { adb logcat -d -s Capacitor Capacitor/Console chromium > "$LOG" || true; }
count() { grep -c "$1" "$LOG" || true; }

adb wait-for-device
adb install -r "$APK"
adb logcat -c
adb shell am start -W -n io.github.aimlify.app/.MainActivity
sleep 25
adb exec-out screencap -p > mobile-shots/android-phone.png
adb shell settings put system accelerometer_rotation 0
adb shell settings put system user_rotation 1
sleep 8
adb exec-out screencap -p > mobile-shots/android-phone-landscape.png
adb shell settings put system user_rotation 0

# Wait for the in-app self-test (real Python with NumPy, and a real scikit-learn model).
for _ in $(seq 1 150); do
  capture
  if grep -qE "\[aimlify\] python (ok|failed)" "$LOG" && grep -qE "\[aimlify\] sklearn (ok|failed)" "$LOG"; then break; fi
  sleep 2
done

# The self-test then opens the Python sandbox with its editor centred. Tap the middle of the screen to
# bring up the on-screen keyboard: the row of code keys must appear above it.
for _ in $(seq 1 30); do
  capture
  if grep -qE "\[aimlify\] editor (ready|not found)" "$LOG"; then break; fi
  sleep 2
done
SIZE=$(adb shell wm size | grep -oE "[0-9]+x[0-9]+" | tail -1)
adb shell input tap $(( ${SIZE%x*} / 2 )) $(( ${SIZE#*x} / 2 ))
sleep 4
adb exec-out screencap -p > mobile-shots/android-phone-keyboard.png
capture
if ! grep -q "\[aimlify\] code keys shown" "$LOG"; then
  echo "::error::The row of code keys did not appear when the code editor was tapped"
  grep -E "editor|code keys" "$LOG" | tail -5 || true
  exit 1
fi
adb shell input keyevent 4
sleep 1

# Android recreates the activity when the font size changes: the app must start again.
READY=$(count "\[aimlify\] ready")
adb shell settings put system font_scale 1.3
for _ in $(seq 1 45); do
  capture
  if [ "$(count "\[aimlify\] ready")" -gt "$READY" ]; then break; fi
  sleep 2
done
sleep 5
adb exec-out screencap -p > mobile-shots/android-phone-large-text.png
capture

if ! grep -q "\[aimlify\] onboarding selection visible" "$LOG" || ! grep -q "\[aimlify\] lab xp ok" "$LOG"; then
  echo "::error::Onboarding choices were not visibly selected, or a lab gave XP without being used"
  grep -E "onboarding selection|lab xp" "$LOG" || true
  exit 1
fi
if grep -q "\[boot-guard\]" "$LOG" || [ "$READY" -eq 0 ] || [ "$(count "\[aimlify\] ready")" -le "$READY" ]; then
  echo "::error::The Android app did not start correctly, or did not come back after being recreated"
  grep -E "Console|boot-guard|BridgeActivity|App destroyed" "$LOG" | tail -30 || true
  exit 1
fi
grep -oE "\[aimlify\] (python|sklearn) [a-z]+.*" "$LOG" || true
if ! grep -q "\[aimlify\] python ok" "$LOG" || ! grep -q "\[aimlify\] sklearn ok" "$LOG"; then
  echo "::error::Python or scikit-learn did not work in the Android app"
  exit 1
fi
echo "Android app started, onboarding choices show, labs need a tap before giving XP, the code keys appear above the keyboard, the app came back after being recreated, and Python and scikit-learn work."
