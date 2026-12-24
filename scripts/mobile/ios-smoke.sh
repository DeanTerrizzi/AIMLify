#!/usr/bin/env bash
# Boots an iPhone and an iPad simulator, installs the simulator build, launches it, checks that the
# app started (it logs "[aimlify] ready"), that the in-app self-test passed (Python, scikit-learn, visible
# onboarding choices, no lab XP without interaction, an answer from the reminders plugin) and saves screenshots
# plus the console output.
set -euo pipefail
APP="build/ios-sim/Build/Products/Debug-iphonesimulator/App.app"
mkdir -p mobile-shots
pick() {
  xcrun simctl list devices available -j | python3 -c "
import json, sys
devices = json.load(sys.stdin)['devices']
cands = [d for runtime, ds in devices.items() if 'iOS' in runtime for d in ds if d['name'].startswith('$1')]
print(cands[-1]['udid'] if cands else '')"
}
status=0
for kind in iPhone iPad; do
  UDID=$(pick "$kind")
  if [ -z "$UDID" ]; then echo "No $kind simulator available"; continue; fi
  name=$(echo "$kind" | tr 'A-Z' 'a-z')
  xcrun simctl boot "$UDID" || true
  xcrun simctl bootstatus "$UDID" -b
  xcrun simctl install "$UDID" "$APP"
  # Capacitor prints the web console to stdout in debug builds; NSUnbufferedIO flushes it immediately.
  SIMCTL_CHILD_NSUnbufferedIO=YES xcrun simctl launch --stdout="$PWD/mobile-shots/ios-$name-console.txt" --stderr="$PWD/mobile-shots/ios-$name-stderr.txt" "$UDID" io.github.aimlify.app
  sleep 30
  xcrun simctl io "$UDID" screenshot "mobile-shots/ios-$name.png"
  log="mobile-shots/ios-$name-console.txt"
  # Wait for the in-app self-test: real Python with NumPy, a real scikit-learn model, then the onboarding and
  # lab-XP checks (they end when the self-test opens the code editor).
  for _ in $(seq 1 180); do
    if grep -qE "\[aimlify\] editor (ready|not found)" "$log"; then break; fi
    sleep 2
  done
  if grep -q "\\[boot-guard\\]" "$log" || ! grep -q "\[aimlify\] ready" "$log"; then
    echo "::error::The app did not start correctly on the $kind simulator"
    tail -20 "$log" || true
    status=1
  elif ! grep -q "\[aimlify\] python ok" "$log" || ! grep -q "\[aimlify\] sklearn ok" "$log"; then
    echo "::error::Python or scikit-learn did not work on the $kind simulator"
    grep -E "\[aimlify\]" "$log" || true
    status=1
  elif ! grep -q "\[aimlify\] onboarding selection visible" "$log" || ! grep -q "\[aimlify\] lab xp ok" "$log"; then
    echo "::error::Onboarding choices were not visibly selected, or a lab gave XP without being used, on the $kind simulator"
    grep -E "\[aimlify\]" "$log" || true
    status=1
  elif ! grep -q "\[aimlify\] reminders ok" "$log"; then
    echo "::error::The reminders plugin did not answer on the $kind simulator"
    grep -E "\[aimlify\]" "$log" || true
    status=1
  else
    echo "$kind: app started; Python and scikit-learn work; onboarding choices show; labs need a tap before giving XP; reminders are available."
  fi
  xcrun simctl shutdown "$UDID" || true
done
exit $status
