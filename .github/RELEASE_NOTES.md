## What's new in 0.2.0: Proof of Skill 🛠️

AIMLify, the free app for becoming an AI or machine learning engineer, now helps you prove what you can do.

- **Four portfolio projects** you build step by step, checked by real pytest tests in the app, then export as GitHub-ready repositories: **Your own PyTorch** (an autograd library that learns to read digits), **Tiny GPT** (a transformer trained on Shakespeare, running on your own library), **Ask the Docs** (search and cited answers over AIMLify's lessons, with an honest evaluation) and **Ship It** (a churn model with validation, a Docker web service and drift monitoring).
- **Five timed track exams** drawn from 301 questions and 12 coding tasks. Pass at 70%, retake with fresh questions, and review every answer with a score for each topic.
- **Readiness scores** for ML Engineer, AI Engineer, Infrastructure, Research and Data Science, with the three best next steps on Home. A guide to what to do next, not a job guarantee.
- **9 new achievements**, search for projects and exams, and two optional Colab notebooks that take Tiny GPT and Ask the Docs further on a free GPU.

Updating keeps all your progress.

## Download

| Platform | File |
|---|---|
| **macOS (Apple Silicon, M1 and later)** | `AIMLify-<version>-mac-arm64.dmg` |
| **macOS (Intel)** | `AIMLify-<version>-mac-x64.dmg` |
| **Windows 10/11 (64-bit)** | `AIMLify-Setup-<version>.exe` |
| **Android phones and tablets** | `AIMLify-<version>-android.apk` |
| **iPhone and iPad** | `AIMLify-<version>-ios-unsigned.ipa` (sideload, see below) |

### First launch

The builds are not yet signed with paid Apple or Microsoft certificates, so your OS will ask you to confirm:

- **macOS:** open the `.dmg`, drag AIMLify to Applications, then **right-click → Open** the first time (on macOS 15+, use *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Android:** open this page on your phone and tap the `.apk`. The first time, Android asks you to allow installs from your browser; allow it, then tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**. Future updates install straight over it and keep your progress.
- **iPhone and iPad:** Apple only installs App Store and TestFlight apps directly, so this build is unsigned. Install it with a sideloading tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) using your Apple ID (re-sign it every 7 days).

Windows installs update themselves automatically; on macOS, Android, iPhone and iPad the app shows a banner with a download link when a new version is out.

See the [changelog](https://github.com/DeanTerrizzi/AIMLify/blob/main/src/content/changelog.md) for the full list.
