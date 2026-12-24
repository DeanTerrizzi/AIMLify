<p align="center">
  <img src="build/icon.png" width="120" alt="AIMLify icon" />
</p>

<h1 align="center">AIMLify</h1>

<p align="center">
  <b>Learn AI and machine learning by building it, from your first line of maths and code to transformers, GPUs and PhD-level research.</b><br/>
  Interactive lessons · hands-on labs · real Python · portfolio projects · paper replications · exams · interview prep · desktop, phones, tablets and any browser.
</p>

<p align="center">
  <b><a href="https://deanterrizzi.github.io/AIMLify/">Open AIMLify in your browser</a></b> or <a href="#download">download the app</a>. Both are free, with no account.
</p>

<p align="center">
  <a href="https://github.com/DeanTerrizzi/AIMLify/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/DeanTerrizzi/AIMLify?label=download&color=6366f1"></a>
  <a href="https://github.com/DeanTerrizzi/AIMLify/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DeanTerrizzi/AIMLify/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-macOS%20%7C%20Windows%20%7C%20Linux%20%7C%20Android%20%7C%20iOS%20%7C%20browser-0891b2">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-34d399"></a>
</p>

<p align="center">
  <img src="docs/screenshots/home.png" alt="AIMLify home screen" width="900" />
</p>

---

AIMLify is a free, open-source app for becoming an **AI or machine learning engineer**, or a researcher. It starts from zero, with maths and Python from scratch. It goes all the way to:

- training transformers, writing GPU kernels and serving LLMs at scale;
- post-training with RLHF and DPO;
- the theory and research methods of a PhD.

The interview preparation to get hired comes at the end. Every concept comes with something to **do**: a quiz, a simulation to play with, a problem to crack, or Python to write and test.

It's built to make you job-ready. It can't promise you a job, but it covers what employers test, makes you practise it, and helps you prove it:

- projects that end up on your GitHub, including replications of published papers and a first paper of your own;
- a timed exam for each track;
- a readiness score for the role you want.

## What's inside

| | |
|---|---|
| 📚 **289 interactive lessons** | Eight tracks, from **Maths from Zero** and **Python from Zero** to a PhD qualifying exam: **Input Layer** (foundations), **Hidden Layers** (core ML, statistical learning and deep learning), **The Forge** (engineering: PyTorch internals, LLM apps, AI engineering, agents, fine-tuning, training at scale, inference, MLOps and production, system design, responsible AI), **Attention Heads** (specialisms: vision, language and speech, multimodal models, time series, recommenders, graphs, causal inference), **Compute Graph** (systems: data-intensive systems, stream processing, framework internals, GPU programming, efficient models, distributed training and serving), **Latent Space** (research: theory, modern LLMs, generative models, RL, post-training, reasoning, interpretability, safety), **Output Layer** (careers and interviews) and **Backward Pass** (doctoral: proofs and analysis, optimisation and learning theory, graphical models, research methods, the PhD path). About 112 hours of material with 1,378 quiz questions. |
| 🧪 **80 interactive labs** | Train a neural network and watch its decision boundary form, step through gradient descent and optimisers, and see vanishing gradients, convolutions, attention heads, a BPE tokenizer, temperature sampling and beam search. Run a 2-D diffusion model, RAG retrieval and an agent loop. Match images to captions with a tiny CLIP, and pick the best of many answers with votes and verifiers. Size GPU memory, read the roofline, tile a matrix multiplication, step through an all-reduce, quantise, prune and decode speculatively. Route tokens through a mixture of experts, and watch LSM-trees, replication, consistent hashing and stream watermarks at work. Explore scaling laws, ROC curves, leakage, calibration, drift, fairness and differential privacy, splines, survival curves, forecasts, causal graphs, Bayesian networks, kernels, concentration bounds, sparse autoencoders, AI control, Q-learning and bandits. |
| 🐍 **269 Python exercises** | Implement the real thing (backprop, Adam, attention, k-means, BM25, KV caching, LoRA, DPO, GRPO and more) and get instant feedback from hidden tests. Python runs on your own device via [Pyodide](https://pyodide.org), with NumPy, pandas, scikit-learn, SciPy and matplotlib. Python and NumPy are part of the app, so most exercises work offline. |
| 🛠️ **14 projects** | **Portfolio projects**: Your own PyTorch, Tiny GPT, Ask the Docs, Ship It, The Agent Harness, The Recommender and FlashAttention from Scratch. **Paper replications**: memorising random labels, double descent, the lottery ticket hypothesis, label smoothing, scaling laws and DPO; each tests the paper's claims. **Your First Paper**: preregister, pilot, run a confirmatory study and write it up. 78 steps checked by real pytest tests, hints that never give the answer away, and a GitHub-ready repository at the end with your README, results, tests and CI. |
| 📝 **8 track exams** | Timed exams drawn from 655 questions and 21 coding tasks, including a 60-minute qualifying exam for the Backward Pass. Pass at 70%, retake with questions you haven't seen, and review every answer with a score for each topic. |
| 📈 **Readiness scores** | A score from 0 to 100 for ML Engineer, AI Engineer, Infrastructure, Research and Data Science, built from your lessons, practice, exams, projects and interview practice, with the next steps worth most. A guide to what to do next, not a guarantee. |
| 🔥 **Real PyTorch on a GPU** | Six Colab notebooks: PyTorch basics, a tiny GPT you train yourself, a hands-on GPU speed lab, and three that take the projects further (port your Tiny GPT to PyTorch, put an open-source LLM behind Ask the Docs, and run your FlashAttention on a GPU). Free GPU, one click away. See [notebooks/](notebooks/). |
| 🎯 **448 practice problems** | 28 topics, from probability, maths and learning theory to computer vision, recommenders, data systems, GPUs, causal inference, research methods and AI safety. They include 64 coding challenges with hidden tests, 18 AI-assisted problems where you fix an assistant's buggy draft, and 27 open design cases. Hints and full solutions, plus a daily challenge. |
| 🎤 **Interview prep** | **Interview Loops**: a full onsite of four timed rounds for your role. A timed **Coding Round** in four formats. A **Napkin Math Sprint**, the **Training Run Doctor** (diagnose sick loss curves), a **Metrics & Probability Gauntlet**, a **Tensor Shape Sprint**, and timed **Mock Interviews** for ML engineer, AI engineer, infrastructure, research, data science and system design roles. |
| 🧠 **Spaced repetition** | 440 flashcards in 25 decks, including "numbers every ML engineer should know" and landmark papers, on a Leitner schedule. |
| 📖 **Study tools** | A 454-term glossary linked to the lessons, "Go deeper" reading for every module (books by chapter, papers and free courses), notes on any lesson that you can export as Markdown, and a cheat sheet for every module. |
| 🌟 **Motivation that works** | XP, levels and ranks, daily goals, streaks, 61 achievements and a friendly robot guide named Aimi. Study reminders on phones, if you want them. Light and dark themes. |
| 🔍 **Checked, and open to correction** | Everything was read again for version 0.6.0, and anything doubtful was checked against the original papers and documentation. Automated tests cover every formula, coding exercise and project. No outside experts have reviewed the content yet, so if you find a mistake, please report it with the link on the page. |

### The curriculum

| Track | Modules |
|---|---|
| **Input Layer** · Beginner | Welcome to AI & ML · Maths from Zero · Python from Zero · Python & NumPy for ML · Linear Algebra for ML · Calculus & Optimization · Probability & Information · Statistics & Experiments · The Engineer’s Toolkit |
| **Hidden Layers** · Intermediate | Supervised Learning · Evaluating Models Honestly · Trees, Ensembles & Classic ML · Running an ML Project · Unsupervised Learning · Statistical Learning · Neural Networks from Scratch · Deep Learning Architectures |
| **The Forge** · Engineering | Build Your Own PyTorch · LLM Engineering · AI Engineering · Agents · Fine-Tuning · Data & Features for ML · Training at Scale · Inference & Serving · MLOps & Production · ML in Production · ML System Design · Responsible AI |
| **Attention Heads** · Specialist | Computer Vision · Language & Speech · Multimodal Models · Time Series & Forecasting · Recommender Systems · Graph Machine Learning · Causal Inference |
| **Compute Graph** · Systems | Data-Intensive Systems · Batch & Stream Processing · Inside ML Frameworks · GPU Programming · Efficient Models · Distributed Training & Serving |
| **Latent Space** · Advanced | Learning Theory · Probabilistic & Bayesian ML · Transformers & LLMs in Depth · Building Modern LLMs · Generative Models · Reinforcement Learning · Post-training & Alignment · Reasoning & Test-Time Compute · Interpretability & Robustness · AI Safety Research · Research Rigor |
| **Output Layer** · Career | Breaking Into AI & ML · Interview Mastery · Interviews Under Real Conditions · Build Your Edge |
| **Backward Pass** · Doctoral | Mathematical Maturity · Optimisation Theory · Statistical Learning Theory · Graphical Models & Information · Research Methods · The PhD Path |

## Screenshots

| | |
|---|---|
| ![Lesson with an embedded attention lab](docs/screenshots/lesson.png) | ![Neural network playground](docs/screenshots/lab.png) |
| **Lessons** with live, embedded labs | **Labs** like the neural network playground |
| ![Python exercise](docs/screenshots/python.png) | ![Training Run Doctor](docs/screenshots/doctor.png) |
| **Python exercises** checked by hidden tests | **Training Run Doctor**: diagnose the loss curve |
| ![Practice problem](docs/screenshots/practice.png) | ![Light theme](docs/screenshots/light.png) |
| **Practice Arena** with hints and solutions | Light theme, with the 2-D diffusion lab |
| ![Project step](docs/screenshots/project.png) | ![Readiness by role](docs/screenshots/readiness.png) |
| **Projects**: real files, real tests | **Readiness** for five roles, with next steps |
| ![Your path from zero to PhD](docs/screenshots/path.png) | ![Interview Loop](docs/screenshots/loop.png) |
| **Your Path**, from zero to PhD, with a placement quiz | **Interview Loops**: a full onsite, round by round |
| ![Convergence proofs in the Backward Pass](docs/screenshots/maths.png) | ![Matching images to text](docs/screenshots/clip.png) |
| **Theory**, with every formula explained | **New in 0.6.0**: train a tiny CLIP and watch it name new pictures |

<p align="center">
  <img src="docs/screenshots/phone.png" alt="Home, a lesson, a lab and a problem on a phone" width="900" /><br/>
  <b>On your phone</b>: the same lessons, labs and practice
</p>

## Download

**In your browser:** open **[deanterrizzi.github.io/AIMLify](https://deanterrizzi.github.io/AIMLify/)**. It's the full app with nothing to install, and you can add it to your Home Screen, Dock or desktop. It needs Chrome or Edge 112, Firefox 128 or Safari 16.4, or later.

**As an app:** grab the latest version from the **[Releases page](https://github.com/DeanTerrizzi/AIMLify/releases/latest)**:

| Platform | File |
|---|---|
| macOS: Apple Silicon (M1 and later) | `AIMLify-<version>-mac-arm64.dmg` |
| macOS: Intel | `AIMLify-<version>-mac-x64.dmg` |
| Windows 10/11 (64-bit) | `AIMLify-Setup-<version>.exe` |
| Android phones and tablets (Android 7+) | `AIMLify-<version>-android.apk` |
| iPhone and iPad (iOS 15+) | `AIMLify-<version>-ios-unsigned.ipa` (see below) |
| Linux (64-bit) | `AIMLify-<version>-linux-x86_64.AppImage` |

Requires macOS 12 (Monterey) or later, Windows 10 or later, a 64-bit Linux desktop, Android 7 or later, or iOS 15 or later.

**First launch.** The builds aren't signed with paid Apple or Microsoft certificates yet, so your OS will ask you to confirm:

- **macOS:** drag AIMLify into Applications, then **right-click → Open** the first time. On macOS 15+, open it once, then go to *System Settings → Privacy & Security* and click **Open Anyway**. If macOS reports the app as "damaged", run `xattr -cr /Applications/AIMLify.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Linux:** make the file executable (`chmod +x AIMLify-*.AppImage`, or tick "Allow executing file as program" in its properties), then open it. If it doesn't start, install FUSE 2: `sudo apt install libfuse2`, or `libfuse2t64` on Ubuntu 24.04 and later.
- **Android:** open the release page on your phone and download the `.apk`. Android asks you to allow installs from your browser the first time (*Settings → Apps → Special app access → Install unknown apps*). Then open the file and tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**.
- **iPhone and iPad:** the browser version is the easy way: open it in Safari, tap **Share**, then **Add to Home Screen**. Apple only lets App Store and TestFlight apps install directly, so the `.ipa` is unsigned. You can sideload it with a tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) and a free Apple ID (sideloaded apps must be re-signed every 7 days). TestFlight and App Store builds will follow.

**Updates.** Windows installs update automatically in the background. On macOS, Linux, Android and iOS, AIMLify shows a banner with a download link whenever a new version is released. The browser version offers to reload when there's a new one.

**Your data.** There's no account and no tracking.

- **Progress** stays on your device: on desktop, in a JSON file in your user-data folder; in the browser version, in that browser. Export a backup from Settings to keep a copy or to move to another device. Importing one combines it with the progress already there.
- **Python** runs on your device, in a sandbox. Larger packages, such as pandas and scikit-learn, are downloaded from the jsDelivr CDN the first time an exercise needs them, and then kept.
- **Reminders** on phones are off until you turn them on. The phone creates them itself, without a server.
- **What uses the internet:** the apps ask GitHub whether there's a new version. The browser version is hosted on GitHub Pages, and [GitHub logs visitors' IP addresses](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages#data-collection) for security. Reporting a mistake opens a public form on GitHub. The Colab notebooks run on Google's servers, under your own Google account. Both open only when you choose to.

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
| `npm run check:wrong-answers` | Make small mistakes in every exercise's solution, and list the ones its tests don't catch (needs [uv](https://docs.astral.sh/uv/)) |
| `npm run check:projects` | Run every portfolio project's reference solution against its tests in Pyodide, check each starter fails, and write the reference exports to `build/project-exports/` |
| `npm run typecheck` | TypeScript checks for the renderer and the Electron main process |
| `npm run check:phone` | Build the app, open every page at the size of a small phone (360 × 844) and fail on any formula, text, button or input tip that doesn't fit |
| `npm run check:offline` | Drive the built app with the network cut, and check that Python still works |
| `npm run check:phone-app` | Check reminders, backups and Python in the phone build, with a stand-in for the phone |
| `npm run build:web` / `check:web` | Build the browser version into `dist-web/`, and check that it installs, updates and works offline |
| `npm run dist:mac` / `dist:win` / `dist:linux` | Build installers into `release/` |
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
    projects/NN-id/    projects: steps, data, export templates
    exams/*.md         one question bank per track
    glossary.md        terms for the Glossary page and search
    curriculum.ts    tracks & modules
    readings.ts      "Go deeper" reading for each module
    changelog.md     shown in-app as "What's new"
  widgets/           the interactive labs
  pages/             app screens
  components/        UI kit, charts, quiz engine, code exercises
  lib/               ML library (models, neural nets, language, systems, RL), drills, Python runtime
  store/             progress, XP, streaks, achievements, flashcard scheduling
web/                 the browser version's icons and service worker
notebooks/           Colab notebooks with real PyTorch
android/, ios/       native projects (Capacitor)
tests/               unit tests and content validation
content-plugin.mts   parses lessons, problems, flashcards and exams at build time
python-plugin.mts    puts Python and NumPy inside the app
web-plugin.mts       turns the build into the browser version
```

## Contributing content

Lessons, problems, flashcards, exams and glossary terms are **plain Markdown files** with a few small extensions (quizzes, embedded labs, coding exercises). Adding a lesson is as simple as dropping a file into `src/content/lessons/...`. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the formats and the review checklist, and **[ROADMAP.md](ROADMAP.md)** for what's planned.

Found a mistake? Use the "Report it on GitHub" link on the page, or [open an issue](https://github.com/DeanTerrizzi/AIMLify/issues/new/choose). You don't need to know the right answer to report a wrong one.

## Releasing an update

1. Add content or features, update `src/content/changelog.md`, the highlights in `src/content/releases.ts` and the GitHub release text in `.github/RELEASE_NOTES.md`, and bump `version` in `package.json`. Then store a sample of the new version's progress for later versions to be tested with: `SAVE_AS=0.7.0 npx vitest run tests/old-saves.test.ts`.
2. Commit, then tag and push, for example `git tag v0.7.0 && git push origin main --tags`.
3. GitHub Actions builds the macOS, Windows, Linux, Android and iOS apps and publishes a GitHub Release. Installed apps detect the new version automatically.
4. When the release is out, the same version is published to GitHub Pages as the browser version.

## Disclaimer

AIMLify is an educational project. Company names, hiring processes and interview formats are described for orientation, change over time, and should be confirmed with primary sources. Figures such as hardware specifications and model sizes are approximate and change quickly.

## License

[MIT](LICENSE)

The app includes [Pyodide](https://github.com/pyodide/pyodide) (Mozilla Public License 2.0), [CPython](https://github.com/python/cpython) (Python Software Foundation License) and [NumPy](https://github.com/numpy/numpy) (BSD 3-Clause).
