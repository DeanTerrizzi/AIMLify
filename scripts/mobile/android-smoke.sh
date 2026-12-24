#!/usr/bin/env bash
# Installs the freshly built APK on a running Android emulator, launches it without any connection and checks
# that the app started (it logs "[aimlify] ready") and ran real Python; then goes online and checks scikit-learn,
# that a study reminder appears, that the row of code keys can be seen above the on-screen keyboard, and that the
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
row_is() { # <above|no longer above> <seconds>: waits until that's the latest news of the row of code keys
  local end=$((SECONDS + $2))
  while :; do
    capture
    if grep -oE "\[aimlify\] code keys (no longer )?above" "$LOG" | tail -1 | grep -q "keys $1\$"; then return 0; fi
    if [ "$SECONDS" -ge "$end" ]; then return 1; fi
    sleep 0.5
  done
}
keyboard_state() { # what the app and Android each say about the keyboard
  echo "In front: $(in_front)"
  grep -oE "\[aimlify\] (editor|code keys).*" "$LOG" | tail -8 || true
  adb shell dumpsys input_method | grep -oE "mInputShown=[a-z]+" | sort -u || true
  adb shell dumpsys window | grep -E "type=ime.*frame" | sort -u | head -4 || true
  adb shell dumpsys activity top | grep -E "DecorView|WebView\{" | tail -4 || true
}

adb wait-for-device
adb logcat -G 16M || true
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

# The self-test then opens the Python sandbox with its editor centred. Tapping the middle of the screen brings up the
# on-screen keyboard: the page must make room for it, with the row of code keys in view just above. The app says when
# that's so. This must work every time, also right after a look at the notifications.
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
for n in 1 2 3 4 5 6; do
  if [ $((n % 2)) -eq 0 ]; then
    adb shell cmd statusbar expand-notifications
    sleep 2
    adb shell cmd statusbar collapse
    sleep 1
  fi
  tap_middle
  if ! row_is "above" 30; then
    adb exec-out screencap -p > mobile-shots/android-phone-keyboard-problem.png
    echo "::error::The row of code keys could not be seen above a keyboard after tapping the code editor (time $n)"
    keyboard_state
    exit 1
  fi
  if [ "$n" -eq 1 ]; then
    sleep 1
    adb exec-out screencap -p > mobile-shots/android-phone-keyboard.png
    keyboard_state
  fi
  adb shell input keyevent 4 # the Back key closes the keyboard
  if ! row_is "no longer above" 30; then
    adb exec-out screencap -p > mobile-shots/android-phone-keyboard-problem.png
    echo "::error::The page did not get its space back after the keyboard was closed (time $n)"
    keyboard_state
    exit 1
  fi
done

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
echo "Android app started, Python works offline and scikit-learn online, onboarding choices show, labs need a tap before giving XP, a reminder appeared, the code keys can be seen above the keyboard, and the app came back after being recreated."
