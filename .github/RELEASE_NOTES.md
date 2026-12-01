## What's new in 0.5.0: Signal & Noise 📡

- **12 hands-on lessons** in three new modules: **Research Data Engineering** (cleaning market data, bars from ticks, storing ticks), **Financial ML, Hands-On** (fractional differentiation, sample weights, purged and combinatorial cross-validation, feature importance and bet sizing) and **Rates & Credit in Code** (SOFR curves, normal-vol options, Bermudan swaptions by Monte Carlo, CDS survival curves, cross-currency swaps).
- **4 new labs:** Bars from Ticks, Fractional Differentiation, Cross-Validation Leakage and a SOFR Curve Builder.
- **18 new coding exercises** in the lessons (one in C++) and **27 new practice problems**, plus two flashcard decks.
- **On phones and tablets:** a row of code keys above the on-screen keyboard (Tab, brackets, operators, cursor keys, undo) while you write code.
- After updating, a short card shows what's new and takes you straight to it; new labs and problems carry a **NEW** badge.

## Download

| Platform | File |
|---|---|
| **macOS (Apple Silicon — M1/M2/M3/M4)** | `AIMLify-<version>-mac-arm64.dmg` |
| **macOS (Intel)** | `AIMLify-<version>-mac-x64.dmg` |
| **Windows 10/11 (64-bit)** | `AIMLify-Setup-<version>.exe` |
| **Android phones and tablets** | `AIMLify-<version>-android.apk` |
| **iPhone and iPad** | `AIMLify-<version>-ios-unsigned.ipa` (sideload, see below) |

### First launch

The builds are not yet signed with paid Apple/Microsoft certificates, so your OS will ask you to confirm:

- **macOS:** open the `.dmg`, drag AIMLify to Applications, then **right-click → Open** the first time (on macOS 15+, use *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Android:** open this page on your phone and tap the `.apk`. The first time, Android asks you to allow installs from your browser; allow it, then tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**. Future updates install straight over it and keep your progress.
- **iPhone and iPad:** Apple only installs App Store and TestFlight apps directly, so this build is unsigned. Install it with a sideloading tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) using your Apple ID (re-sign it every 7 days).

Windows installs update themselves automatically; on macOS, Android, iPhone and iPad the app shows a banner with a download link when a new version is out.

See the [changelog](https://github.com/DeanTerrizzi/AIMLify/blob/main/src/content/changelog.md) for what's new.
