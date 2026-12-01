## What's new in 0.1.0: First Epoch 🌱

The first release of AIMLify, a free app for becoming an AI or machine learning engineer.

- **116 interactive lessons** in five tracks: **Input Layer** (foundations), **Hidden Layers** (core ML and deep learning), **The Forge** (PyTorch internals, training at scale, inference, LLM apps, MLOps, system design), **Latent Space** (research: transformers, generative models, RL, post-training, interpretability) and **Output Layer** (careers and interviews).
- **42 hands-on labs:** neural networks, optimisers, attention, tokenizers, diffusion, RAG, GPU memory, the roofline, scaling laws, calibration, Q-learning and more.
- **123 Python exercises** with hidden tests (NumPy, pandas, scikit-learn), plus **three Colab notebooks** with real PyTorch on a free GPU, including a tiny GPT you train yourself.
- **165 practice problems**, **184 flashcards**, interview drills (Napkin Math, Training Run Doctor, Metrics & Probability Gauntlet, Tensor Shape Sprint) and mock interviews for every ML role.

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
