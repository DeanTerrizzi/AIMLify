<p align="center">
  <img src="build/icon.png" width="120" alt="Quantiverse icon" />
</p>

<h1 align="center">Quantiverse</h1>

<p align="center">
  <b>Learn quantitative finance, programming and research — from first principles to the research frontier.</b><br/>
  Interactive lessons · hands-on labs · interview prep · a desktop app for macOS and Windows.
</p>

<p align="center">
  <a href="https://github.com/DeanTerrizzi/Quantiverse/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/DeanTerrizzi/Quantiverse?label=download&color=8b5cf6"></a>
  <a href="https://github.com/DeanTerrizzi/Quantiverse/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DeanTerrizzi/Quantiverse/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-macOS%20%7C%20Windows-d946ef">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-34d399"></a>
</p>

<p align="center">
  <img src="docs/screenshots/home.png" alt="Quantiverse home screen" width="900" />
</p>

---

Quantiverse is a free, open-source desktop app that takes you from "what is a probability?" to stochastic calculus, market microstructure and machine-learning research — with the interview preparation to land a quant job at the end. Every concept comes with something to **do**: a quiz, a simulation to play with, a problem to crack, or Python code to write and test.

## What's inside

| | |
|---|---|
| 🚀 **129 interactive lessons** | Five tracks — **Launchpad** (beginner), **Orbit** (intermediate), **Engine Room** (quant developer), **Deep Space** (advanced) and **Mission Control** (careers) — with math, worked examples, callouts and over 640 quiz questions. Topics run from probability, SQL and modern C++ to Heston, rough volatility, SOFR curves, Bermudan swaptions, financial machine learning, low-latency systems and reinforcement learning. |
| 🧪 **42 interactive labs** | Simulations you can poke: CLT, Bayes, GBM, GARCH, Black–Scholes Greeks, binomial trees, Monte Carlo, delta hedging, efficient frontiers, Kelly, VaR, pairs trading, a live order book, Avellaneda–Stoikov market making, Almgren–Chriss execution, backtest overfitting, Heston calibration, rough volatility, a Q-learning execution agent, futures curves, AMMs, a CPU cache simulator, a branch predictor, parallel speedup, a C++ playground, bars from ticks, fractional differentiation, cross-validation leakage and a SOFR curve builder. |
| 🎯 **218 practice problems** | Interview-grade probability puzzles, expected-value games, brainteasers, statistics and financial ML, derivatives and rates, stochastic calculus, risk, credit and FX markets, algorithms, calculus and linear algebra, C++ and systems, and Fermi questions — with hints and full solutions — plus a daily challenge. |
| 🐍 **Real Python and C++** | 90 coding exercises and challenges with hidden tests. Python runs locally via [Pyodide](https://pyodide.org), with NumPy, pandas, SQLite and matplotlib. C++23 is compiled with GCC 15 on [Compiler Explorer](https://godbolt.org), with an assembly view. |
| 🎤 **Interview prep** | An 80-in-8 **Mental Math Sprint**, a **Probability Gauntlet**, a **Sequences Sprint**, a **Market-Making Game** (dice, cards and Fermi modes) where informed traders try to pick you off, and timed **Mock Interviews** in six flavours. |
| 🧠 **Spaced repetition** | 227 flashcards across 13 decks (formulas, Greeks, stochastic calculus, markets, advanced models, systems and C++, research data and financial ML, rates and credit, interview numbers) on a Leitner schedule. |
| 🌟 **Motivation that works** | XP, levels and ranks, daily goals, streaks, 33 achievements and a cheerful mascot named Quasi. Light and dark themes. |

### The curriculum

| Track | Modules |
|---|---|
| **Launchpad** · Beginner | Welcome to Quant · Probability Foundations · Statistics for Quants · The Math Toolkit · Returns, Risk & Money · Python for Quants · The Engineer’s Toolkit |
| **Orbit** · Intermediate | Stochastic Processes · Options & Derivatives · Black–Scholes & the Greeks · Portfolio Theory · Time Series & Econometrics · Simulation, Backtesting & Risk |
| **Engine Room** · Developer | Modern C++ for Quant Libraries · Numerical Engines · Performance Engineering · Trading Systems Engineering · Research Data Engineering |
| **Deep Space** · Advanced | Stochastic Calculus · Advanced Derivatives Pricing · Fixed Income, Rates & Credit · Rates & Credit in Code · Market Microstructure & Execution · Machine Learning for Finance · Financial ML, Hands-On · Portfolio Construction & Research Rigor |
| **Mission Control** · Career | Breaking Into Quant · Interview Mastery · Build Your Edge |

## Screenshots

| | |
|---|---|
| ![Lesson with embedded lab](docs/screenshots/lesson.png) | ![Market-making lab](docs/screenshots/lab.png) |
| **Lessons** with live, embedded labs | **Labs** like Avellaneda–Stoikov market making |
| ![Python exercise](docs/screenshots/python.png) | ![Market-making game](docs/screenshots/market-game.png) |
| **Python exercises** checked by hidden tests | **Market-making game** with informed traders |
| ![Practice problem](docs/screenshots/practice.png) | ![Light theme](docs/screenshots/light.png) |
| **Practice Arena** with hints and solutions | Light theme |

## Download

Grab the latest installer from the **[Releases page](https://github.com/DeanTerrizzi/Quantiverse/releases/latest)**:

| Platform | File |
|---|---|
| macOS — Apple Silicon (M1–M4) | `Quantiverse-<version>-mac-arm64.dmg` |
| macOS — Intel | `Quantiverse-<version>-mac-x64.dmg` |
| Windows 10/11 (64-bit) | `Quantiverse-Setup-<version>.exe` |
| Android phones and tablets (Android 7+) | `Quantiverse-<version>-android.apk` |
| iPhone and iPad (iOS 15+) | `Quantiverse-<version>-ios-unsigned.ipa` (see below) |

Requires macOS 12 (Monterey) or later, Windows 10 or later, Android 7 or later, or iOS 15 or later.

**First launch.** The builds aren't signed with paid Apple/Microsoft certificates yet, so your OS will ask you to confirm:

- **macOS:** drag Quantiverse into Applications, then **right-click → Open** the first time. On macOS 15+, open it once, then go to *System Settings → Privacy & Security* and click **Open Anyway**. If macOS reports the app as "damaged", run `xattr -cr /Applications/Quantiverse.app` in Terminal.
- **Windows:** if SmartScreen appears, click **More info → Run anyway**.
- **Android:** open the release page on your phone and download the `.apk`. Android asks you to allow installs from your browser the first time (*Settings → Apps → Special app access → Install unknown apps*). Then open the file and tap **Install**. If Google Play Protect says it doesn't recognise the developer, tap **More details → Install anyway**.
- **iPhone and iPad:** Apple only lets App Store and TestFlight apps install directly, so the `.ipa` is unsigned. You can sideload it with a tool such as [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) and a free Apple ID (sideloaded apps must be re-signed every 7 days). TestFlight and App Store builds will follow.

**Updates.** Windows installs update automatically in the background. On macOS, Android and iOS, Quantiverse shows a banner with a download link whenever a new version is released.

**Your data.** Progress is stored locally on your device (on desktop, a JSON file in your user-data folder) — no account and no tracking. Export and import backups from Settings. Python runs locally in a sandbox; its runtime (~15 MB) is downloaded from the jsDelivr CDN the first time you run code, then cached. C++ is different: it is compiled and run on [Compiler Explorer](https://godbolt.org), a free public service, so your C++ code is sent there when you run it — the app asks first, and you can turn it off in Settings.

## Build from source

Requirements: [Node.js](https://nodejs.org) 22+.

```bash
git clone https://github.com/DeanTerrizzi/Quantiverse.git
cd Quantiverse
npm install
npm run dev          # Vite dev server + Electron with hot reload
```

| Command | What it does |
|---|---|
| `npm run dev` | Run the app in development mode |
| `npm test` | Unit tests for the math library + validation of every lesson, problem and flashcard (including compiling every LaTeX expression) |
| `npm run check:exercises` | Run every coding exercise's reference solution against its hidden tests in Pyodide |
| `npm run typecheck` | TypeScript checks for the renderer and the Electron main process |
| `npm run dist:mac` / `npm run dist:win` | Build installers into `release/` |
| `npm run screenshots` | Capture screenshots of every main screen with a demo profile |

### Tech stack

Electron 43 · React 19 · TypeScript · Vite · Tailwind CSS 4 · Zustand · KaTeX · CodeMirror · Pyodide · electron-builder. Charts are hand-rolled SVG, using a colour palette validated for colour-blind readers.

> Electron is pinned to the 43.x line because Electron 44+ requires macOS 13; staying on 43 keeps macOS 12 supported.

### Project layout

```
electron/            main process: secure app:// protocol, storage, menus, updates
src/
  content/           ← the curriculum (plain Markdown!)
    lessons/<track>/<module>/NN-slug.md
    problems/*.md
    flashcards/*.md
    curriculum.ts    tracks & modules
    changelog.md     shown in-app as "What's new"
  widgets/           the interactive labs
  pages/             app screens
  components/        UI kit, charts, quiz engine, code exercises
  lib/               quant math (Black–Scholes, trees, stats, RNG), Python runtime
  store/             progress, XP, streaks, achievements, flashcard scheduling
tests/               math unit tests and content validation
```

## Contributing content

Lessons, problems and flashcards are **plain Markdown files** with a few small extensions (quizzes, embedded labs, coding exercises). Adding a lesson is as simple as dropping a file into `src/content/lessons/...`. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the formats and the review checklist, and **[ROADMAP.md](ROADMAP.md)** for what's planned.

## Releasing an update

1. Add content or features, update `src/content/changelog.md`, and bump `version` in `package.json`.
2. Commit, then tag and push: `git tag v0.2.0 && git push origin main --tags`.
3. GitHub Actions builds the macOS and Windows installers and publishes a GitHub Release. Installed apps detect the new version automatically.

## Disclaimer

Quantiverse is an educational project. Nothing in it is investment advice. Firm names, recruiting timelines and interview formats are described for orientation, change over time, and should be confirmed with primary sources.

## License

[MIT](LICENSE)
