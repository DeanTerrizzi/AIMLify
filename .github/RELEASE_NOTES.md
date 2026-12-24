## What's new in 0.6.0: Validation 🔍

AIMLify is the free app for becoming an AI or machine learning engineer, or a researcher. For this release, everything in it was read again from start to finish, and anything doubtful was checked against the original papers and documentation.

- **Checked content.** Facts are corrected and brought up to date, exam answers can no longer be guessed from their length, and the tests for 185 coding exercises are stricter. Formulas, which had slightly wrong sizes and spacing, are now drawn as they should be. A new link on lessons, problems, labs, flashcards and exam questions lets you report a mistake.
- **Python works offline.** Python and NumPy are part of the app now, so most exercises run without a connection. Other packages stay on your device after their first download.
- **A browser version** with nothing to install: [deanterrizzi.github.io/AIMLify](https://deanterrizzi.github.io/AIMLify/).
- **Your progress on two devices.** Importing a backup now combines it with the progress you already have, counts everything once, and can be undone.
- **Study reminders** in the Android and iOS apps, on days you haven't studied yet. They're off until you turn them on.
- **Four new labs**, 80 in all: matching images to text, Bayesian networks, best of N, and catching an untrusted model.
- **Better on phones.** Every page fits a small Android screen, and the number drills work with the iPhone's keyboard.

Updating keeps all your progress.

## Download

| Platform | File |
|---|---|
| **macOS (Apple Silicon, M1 and later)** | `AIMLify-<version>-mac-arm64.dmg` |
| **macOS (Intel)** | `AIMLify-<version>-mac-x64.dmg` |
| **Windows 10/11 (64-bit)** | `AIMLify-Setup-<version>.exe` |
| **Android phones and tablets** | `AIMLify-<version>-android.apk` |
| **iPhone and iPad** | `AIMLify-<version>-ios-unsigned.ipa` (sideload, see below) |
| **Linux (64-bit)** | `AIMLify-<version>-linux-x86_64.AppImage` |
| **Any recent browser** | nothing to download: [open AIMLify](https://deanterrizzi.github.io/AIMLify/) |

### First launch

The builds are not yet signed with paid Apple or Microsoft certificates, so your OS will ask you to confirm:

- **macOS:** open the `.dmg`, drag AIMLify to Applications, then **right-click → Open** the first time (on macOS 15+, use *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Linux:** make the file executable (`chmod +x AIMLify-*.AppImage`, or tick "Allow executing file as program" in its properties), then open it. If it doesn't start, install FUSE 2: `sudo apt install libfuse2`, or `libfuse2t64` on Ubuntu 24.04 and later.
- **Android:** open this page on your phone and tap the `.apk`. The first time, Android asks you to allow installs from your browser; allow it, then tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**. Future updates install straight over it and keep your progress.
- **iPhone and iPad:** the browser version is the easy way: open it in Safari, tap **Share**, then **Add to Home Screen**. Apple only installs App Store and TestFlight apps directly, so the app here is unsigned. Install it with a sideloading tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) using your Apple ID (re-sign it every 7 days).

Windows installs update themselves automatically; on macOS, Linux, Android, iPhone and iPad the app shows a banner with a download link when a new version is out.

See the [changelog](https://github.com/DeanTerrizzi/AIMLify/blob/main/src/content/changelog.md) for the full list.
