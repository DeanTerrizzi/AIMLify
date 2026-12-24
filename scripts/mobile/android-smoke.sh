#!/usr/bin/env bash
# Installs the freshly built APK on a running Android emulator, launches it without any connection and checks
# that the app started (it logs "[aimlify] ready") and ran real Python; then goes online and checks scikit-learn,
# that a study reminder appears, that the row of code keys appears above the on-screen keyboard, and that the
# app comes back when Android recreates it (a system font-size change). Saves screenshots plus the WebView
# console log.
set -euo pipefail
APP=io.github.aimlify.app
APK=android/app/build/outputs/apk/debug/app-debug.apk
LOG=mobile-shots/android-logcat.txt
mkdir -p mobile-shots
capture() { adb logcat -d -s Capacitor Capacitor/Console chromium > "$LOG" || true; }
count() { grep -c "$1" "$LOG" || true; }
in_front() { adb shell dumpsys window | grep mCurrentFocus | head -1 || true; }

adb wait-for-device
# On a slow emulator, Android may report that its own home screen isn't responding, right where this script taps.
# Hide such messages. If AIMLify itself hangs, Android then closes it, and the checks below fail.
adb shell settings put global hide_error_dialogs 1
adb install -r "$APK"
adb shell pm grant $APP android.permission.POST_NOTIFICATIONS
# Python and NumPy ship with the app, so the first run must work in airplane mode.
adb shell cmd connectivity airplane-mode enable
adb logcat -c
adb shell am start -W -n $APP/.MainActivity
sleep 25
adb exec-out screencap -p > mobile-shots/android-phone.png
adb shell settings put system accelerometer_rotation 0
adb shell settings put system user_rotation 1
sleep 8
adb exec-out screencap -p > mobile-shots/android-phone-landscape.png
adb shell settings put system user_rotation 0

# Wait for the in-app self-test: real Python with NumPy offline, then a real scikit-learn model online.
for _ in $(seq 1 60); do
  capture
  if grep -qE "\[aimlify\] python (ok|failed)" "$LOG"; then break; fi
  sleep 2
done
adb shell cmd connectivity airplane-mode disable
for _ in $(seq 1 150); do
  capture
  if grep -qE "\[aimlify\] sklearn (ok|failed)" "$LOG"; then break; fi
  sleep 2
done

# The self-test then plans study reminders and shows one a few seconds later: take a picture of it.
for _ in $(seq 1 60); do
  capture
  if grep -qE "\[aimlify\] reminders (ok|failed)" "$LOG"; then break; fi
  sleep 2
done
adb shell cmd statusbar expand-notifications
sleep 2
adb exec-out screencap -p > mobile-shots/android-phone-reminder.png
adb shell cmd statusbar collapse
sleep 1

# The self-test then opens the Python sandbox with its editor centred. Tap the middle of the screen to
# bring up the on-screen keyboard: the row of code keys must appear above it.
for _ in $(seq 1 30); do
  capture
  if grep -qE "\[aimlify\] editor (ready|not found)" "$LOG"; then break; fi
  sleep 2
done
SIZE=$(adb shell wm size | grep -oE "[0-9]+x[0-9]+" | tail -1)
tap_middle() { adb shell input tap $(( ${SIZE%x*} / 2 )) $(( ${SIZE#*x} / 2 )); }
FRONT=$(in_front)
echo "In front before the tap: $FRONT"
case "$FRONT" in
  *"$APP"*) ;;
  *"Not Responding"*) tap_middle; sleep 2 ;; # a message about another app: this tap closes it
esac
tap_middle
sleep 4
adb exec-out screencap -p > mobile-shots/android-phone-keyboard.png
capture
if ! grep -q "\[aimlify\] code keys shown" "$LOG"; then
  echo "::error::The row of code keys did not appear when the code editor was tapped"
  echo "In front now: $(in_front)"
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
grep -oE "\[aimlify\] (python|sklearn|reminders) [a-z]+.*" "$LOG" || true
if ! grep -q "\[aimlify\] python ok" "$LOG" || ! grep -q "\[aimlify\] sklearn ok" "$LOG"; then
  echo "::error::Python did not work offline, or scikit-learn did not work online, in the Android app"
  exit 1
fi
if ! grep -q "\[aimlify\] reminders ok" "$LOG"; then
  echo "::error::Study reminders were not scheduled or shown in the Android app"
  exit 1
fi
echo "Android app started, Python works offline and scikit-learn online, onboarding choices show, labs need a tap before giving XP, a reminder appeared, the code keys appear above the keyboard, and the app came back after being recreated."
