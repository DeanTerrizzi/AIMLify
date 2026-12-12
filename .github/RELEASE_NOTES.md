## What's new in 0.5.0: Convergence 🎓

AIMLify is the free app for becoming an AI or machine learning engineer, or a researcher. It now starts from zero and goes all the way to PhD-level work.

- **Three new tracks and 173 new lessons**, 289 in all:
  - **Attention Heads**: vision, language and speech, multimodal models, time series, recommenders, graphs and causal inference.
  - **Compute Graph**: data systems, stream processing, framework internals, GPU programming, efficient models, and distributed training and serving.
  - **Backward Pass**: proofs, optimisation and learning theory, graphical models, research methods and a qualifying exam.
- **New modules in the first five tracks**, from Maths from Zero and Python from Zero to agents, fine-tuning, responsible AI, modern LLMs, reasoning and AI safety.
- **34 new labs**, from LSM-trees and all-reduce to mixture-of-experts routing and sparse autoencoders.
- **Ten new projects**:
  - an agent harness, a recommender, and FlashAttention from scratch;
  - six paper replications that test a published claim;
  - **Your First Paper**: preregister, run and write up a real study.
- **Interviews under real conditions**: full Interview Loops, a timed Coding Round, and AI-assisted coding problems.
- **More practice**: 273 new problems, three new track exams and 255 new flashcards.
- **Study tools**: a 454-term glossary, "Go deeper" reading for every module, notes you can export, and a cheat sheet for every module.
- **A Linux version** (AppImage), faster start-up, and formulas that fit on phone screens.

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

### First launch

The builds are not yet signed with paid Apple or Microsoft certificates, so your OS will ask you to confirm:

- **macOS:** open the `.dmg`, drag AIMLify to Applications, then **right-click → Open** the first time (on macOS 15+, use *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Linux:** make the file executable (`chmod +x AIMLify-*.AppImage`, or tick "Allow executing file as program" in its properties), then open it. If it doesn't start, install FUSE 2: `sudo apt install libfuse2`, or `libfuse2t64` on Ubuntu 24.04 and later.
- **Android:** open this page on your phone and tap the `.apk`. The first time, Android asks you to allow installs from your browser; allow it, then tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**. Future updates install straight over it and keep your progress.
- **iPhone and iPad:** Apple only installs App Store and TestFlight apps directly, so this build is unsigned. Install it with a sideloading tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) using your Apple ID (re-sign it every 7 days).

Windows installs update themselves automatically; on macOS, Linux, Android, iPhone and iPad the app shows a banner with a download link when a new version is out.

See the [changelog](https://github.com/DeanTerrizzi/AIMLify/blob/main/src/content/changelog.md) for the full list.
