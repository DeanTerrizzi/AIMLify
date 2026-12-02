<p align="center">
  <img src="build/icon.png" width="120" alt="AIMLify icon" />
</p>

<h1 align="center">AIMLify</h1>

<p align="center">
  <b>Learn AI and machine learning by building it, from your first line of NumPy to transformers, GPUs and research.</b><br/>
  Interactive lessons · hands-on labs · real Python · portfolio projects · exams · interview prep · desktop, Android and iPhone/iPad.
</p>

<p align="center">
  <a href="https://github.com/DeanTerrizzi/AIMLify/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/DeanTerrizzi/AIMLify?label=download&color=6366f1"></a>
  <a href="https://github.com/DeanTerrizzi/AIMLify/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DeanTerrizzi/AIMLify/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-macOS%20%7C%20Windows%20%7C%20Android%20%7C%20iOS-0891b2">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-34d399"></a>
</p>

<p align="center">
  <img src="docs/screenshots/home.png" alt="AIMLify home screen" width="900" />
</p>

---

AIMLify is a free, open-source app for becoming an **AI or machine learning engineer**. It starts at "what is a model?" and goes all the way to training transformers, serving LLMs, post-training with RLHF and DPO, and reading research, with the interview preparation to get hired at the end. Every concept comes with something to **do**: a quiz, a simulation to play with, a problem to crack, or Python to write and test.

It's built to make you job-ready. It can't promise you a job, but it covers what employers test, makes you practise it, and helps you prove it: portfolio projects that end up on your GitHub, a timed exam for each track, and a readiness score for the role you want.

## What's inside

| | |
|---|---|
| 📚 **116 interactive lessons** | Five tracks: **Input Layer** (foundations), **Hidden Layers** (core ML and deep learning), **The Forge** (engineering: PyTorch internals, training at scale, inference, LLM apps, MLOps, system design), **Latent Space** (research: theory, transformers, generative models, RL, post-training, interpretability) and **Output Layer** (careers). About 39 hours of material with 459 quiz questions. |
| 🧪 **42 interactive labs** | Train a neural network and watch its decision boundary form, step through gradient descent and optimisers, see vanishing gradients, convolutions, attention heads, a BPE tokenizer, temperature sampling, a 2-D diffusion model, RAG retrieval, GPU memory, the roofline model, parallelism, quantisation, batching, scaling laws, ROC curves, leakage, calibration, drift, Q-learning and bandits. |
| 🐍 **123 Python exercises** | Implement the real thing (backprop, Adam, attention, k-means, BM25, KV caching, LoRA, DPO, GRPO and more) and get instant feedback from hidden tests. Python runs locally via [Pyodide](https://pyodide.org), with NumPy, pandas, scikit-learn, SciPy and matplotlib. |
| 🛠️ **4 portfolio projects** | **Your own PyTorch** (an autograd library that learns to read handwritten digits), **Tiny GPT** (a transformer trained on Shakespeare, running on your library), **Ask the Docs** (search and cited answers over AIMLify's lessons, with an honest evaluation) and **Ship It** (a churn model taken to production with request validation, a Docker web service and drift monitoring). 26 steps checked by real pytest tests, hints that never give the answer away, and a GitHub-ready repository at the end with your README, results, tests and CI. |
| 📝 **5 track exams** | Timed exams drawn from 301 questions and 12 coding tasks. Pass at 70%, retake with questions you haven't seen, and review every answer with a score for each topic. |
| 📈 **Readiness scores** | A score from 0 to 100 for ML Engineer, AI Engineer, Infrastructure, Research and Data Science, built from your lessons, practice, exams, projects and interview practice, with the next steps worth most. A guide to what to do next, not a guarantee. |
| 🔥 **Real PyTorch on a GPU** | Five Colab notebooks: PyTorch basics, a tiny GPT you train yourself, a hands-on GPU speed lab, and two that take the projects further (port your Tiny GPT to PyTorch, and put an open-source LLM behind Ask the Docs). Free GPU, one click away. See [notebooks/](notebooks/). |
| 🎯 **175 practice problems** | Probability, maths, ML fundamentals, evaluation, deep learning, transformers and LLMs, LLM apps, generative models, RL, system design, napkin maths, ML coding, algorithms, data and MLOps, with hints and full solutions, plus a daily challenge. |
| 🎤 **Interview prep** | A **Napkin Math Sprint** (memory, FLOPs, latency and cost estimates), the **Training Run Doctor** (diagnose sick loss curves), a **Metrics & Probability Gauntlet**, a **Tensor Shape Sprint**, and timed **Mock Interviews** for ML engineer, AI engineer, infrastructure, research, data science and system design roles. |
| 🧠 **Spaced repetition** | 184 flashcards in 12 decks, including "numbers every ML engineer should know" and landmark papers, on a Leitner schedule. |
| 🌟 **Motivation that works** | XP, levels and ranks, daily goals, streaks, 43 achievements and a friendly robot guide named Aimi. Light and dark themes. |

### The curriculum

| Track | Modules |
|---|---|
| **Input Layer** · Beginner | Welcome to AI & ML · Python & NumPy for ML · Linear Algebra for ML · Calculus & Optimization · Probability & Information · Statistics & Experiments · The Engineer’s Toolkit |
| **Hidden Layers** · Intermediate | Supervised Learning · Evaluating Models Honestly · Trees, Ensembles & Classic ML · Unsupervised Learning · Neural Networks from Scratch · Deep Learning Architectures |
| **The Forge** · Engineering | Build Your Own PyTorch · LLM Engineering · Data & Features for ML · Training at Scale · Inference & Serving · MLOps & Production · ML System Design |
| **Latent Space** · Advanced | Learning Theory · Probabilistic & Bayesian ML · Transformers & LLMs in Depth · Generative Models · Reinforcement Learning · Post-training & Alignment · Interpretability & Robustness · Research Rigor |
| **Output Layer** · Career | Breaking Into AI & ML · Interview Mastery · Build Your Edge |

## Screenshots

| | |
|---|---|
| ![Lesson with an embedded attention lab](docs/screenshots/lesson.png) | ![Neural network playground](docs/screenshots/lab.png) |
| **Lessons** with live, embedded labs | **Labs** like the neural network playground |
| ![Python exercise](docs/screenshots/python.png) | ![Training Run Doctor](docs/screenshots/doctor.png) |
| **Python exercises** checked by hidden tests | **Training Run Doctor**: diagnose the loss curve |
| ![Practice problem](docs/screenshots/practice.png) | ![Light theme](docs/screenshots/light.png) |
| **Practice Arena** with hints and solutions | Light theme, with the 2-D diffusion lab |
| ![Portfolio project step](docs/screenshots/project.png) | ![Readiness by role](docs/screenshots/readiness.png) |
| **Portfolio projects**: real files, real tests | **Readiness** for five roles, with next steps |

## Download

Grab the latest version from the **[Releases page](https://github.com/DeanTerrizzi/AIMLify/releases/latest)**:

| Platform | File |
|---|---|
| macOS: Apple Silicon (M1 and later) | `AIMLify-<version>-mac-arm64.dmg` |
| macOS: Intel | `AIMLify-<version>-mac-x64.dmg` |
| Windows 10/11 (64-bit) | `AIMLify-Setup-<version>.exe` |
| Android phones and tablets (Android 7+) | `AIMLify-<version>-android.apk` |
| iPhone and iPad (iOS 15+) | `AIMLify-<version>-ios-unsigned.ipa` (see below) |

Requires macOS 12 (Monterey) or later, Windows 10 or later, Android 7 or later, or iOS 15 or later.

**First launch.** The builds aren't signed with paid Apple or Microsoft certificates yet, so your OS will ask you to confirm:

- **macOS:** drag AIMLify into Applications, then **right-click → Open** the first time. On macOS 15+, open it once, then go to *System Settings → Privacy & Security* and click **Open Anyway**. If macOS reports the app as "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Android:** open the release page on your phone and download the `.apk`. Android asks you to allow installs from your browser the first time (*Settings → Apps → Special app access → Install unknown apps*). Then open the file and tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**.
- **iPhone and iPad:** Apple only lets App Store and TestFlight apps install directly, so the `.ipa` is unsigned. You can sideload it with a tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) and a free Apple ID (sideloaded apps must be re-signed every 7 days). TestFlight and App Store builds will follow.

**Updates.** Windows installs update automatically in the background. On macOS, Android and iOS, AIMLify shows a banner with a download link whenever a new version is released.

**Your data.** Progress is stored locally on your device (on desktop, a JSON file in your user-data folder), with no account and no tracking. Export and import backups from Settings. Python runs locally in a sandbox: its runtime (about 15 MB) is downloaded from the jsDelivr CDN the first time you run code, then cached, and the first scikit-learn exercise downloads about 28 MB more. The Colab notebooks run on Google's servers, under your own Google account, only when you open them.

## Build from source

Requirements: [Node.js](https://nodejs.org) 22+.

```bash
git clone https://github.com/DeanTerrizzi/AIMLify.git
cd AIMLify
npm install
npm run dev          # Vite dev server + Electron with hot reload
```

| Command | What it does |
|---|---|
| `npm run dev` | Run the app in development mode |
| `npm test` | Unit tests for the ML library and drills, plus validation of every lesson, problem, flashcard, project and exam (including compiling every LaTeX expression) |
| `npm run check:exercises` | Run every coding exercise's reference solution against its hidden tests in Pyodide, and check each starter fails |
| `npm run check:projects` | Run every portfolio project's reference solution against its tests in Pyodide, check each starter fails, and write the reference exports to `build/project-exports/` |
| `npm run typecheck` | TypeScript checks for the renderer and the Electron main process |
| `npm run dist:mac` / `npm run dist:win` | Build installers into `release/` |
| `npm run screenshots` | Capture screenshots of every main screen with a demo profile |
| `npm run cap:sync` | Build the web app and sync it into the Android and iOS projects |

The notebooks have their own check: `AIML_QUICK=1 python scripts/run-notebooks.py notebooks/*.ipynb` (needs PyTorch; see [notebooks/README.md](notebooks/README.md)).

### Tech stack

Electron 43 · React 19 · TypeScript · Vite · Tailwind CSS 4 · Zustand · KaTeX · CodeMirror · Pyodide · Capacitor (Android and iOS) · electron-builder. The labs run on a small TypeScript ML library (`src/lib/ml/`) written for the app, and charts are hand-rolled SVG using a colour palette validated for colour-blind readers.

> Electron is pinned to the 43.x line because Electron 44+ requires macOS 13; staying on 43 keeps macOS 12 supported.

### Project layout

```
electron/            main process: secure app:// protocol, storage, menus, updates
src/
  content/           ← the curriculum (plain Markdown!)
    lessons/<track>/<module>/NN-slug.md
    problems/*.md
    flashcards/*.md
    projects/NN-id/    portfolio projects: steps, data, export templates
    exams/*.md         one question bank per track
    curriculum.ts    tracks & modules
    changelog.md     shown in-app as "What's new"
  widgets/           the interactive labs
  pages/             app screens
  components/        UI kit, charts, quiz engine, code exercises
  lib/               ML library (models, neural nets, language, systems, RL), drills, Python runtime
  store/             progress, XP, streaks, achievements, flashcard scheduling
notebooks/           Colab notebooks with real PyTorch
android/, ios/       native projects (Capacitor)
tests/               unit tests and content validation
```

## Contributing content

Lessons, problems and flashcards are **plain Markdown files** with a few small extensions (quizzes, embedded labs, coding exercises). Adding a lesson is as simple as dropping a file into `src/content/lessons/...`. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the formats and the review checklist, and **[ROADMAP.md](ROADMAP.md)** for what's planned.

## Releasing an update

1. Add content or features, update `src/content/changelog.md` and the highlights in `src/content/releases.ts`, and bump `version` in `package.json`.
2. Commit, then tag and push: `git tag v0.3.0 && git push origin main --tags`.
3. GitHub Actions builds the macOS, Windows, Android and iOS apps and publishes a GitHub Release. Installed apps detect the new version automatically.

## Disclaimer

AIMLify is an educational project. Company names, hiring processes and interview formats are described for orientation, change over time, and should be confirmed with primary sources. Figures such as hardware specifications and model sizes are approximate and change quickly.

## License

[MIT](LICENSE)
