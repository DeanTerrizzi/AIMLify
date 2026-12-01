# Roadmap

Quantiverse grows with every release. This is the current plan — suggestions and contributions are welcome via GitHub issues.

## Shipped in 0.5.0

Hands-on research and rates engineering: a **Research Data Engineering** module in the Engine Room (cleaning market data, bars from ticks, tick storage), **Financial ML, Hands-On** in Deep Space (fractional differentiation, sample weights and the sequential bootstrap, purged and combinatorial cross-validation, feature importance and bet sizing), and **Rates & Credit in Code** (SOFR curve building, normal-vol caps, floors and swaptions, Bermudans by least-squares Monte Carlo, CDS survival curves, cross-currency swaps). Four new labs (bars from ticks, fractional differentiation, cross-validation leakage, a SOFR curve builder), 27 problems, two flashcard decks, and a row of code keys above the phone keyboard.

## Shipped in 0.4.1

Fixes for setup choices that didn't show as selected and for labs that gave XP before being used, plus about 60 avatars with skin tones.

## Shipped in 0.4.0

Quantiverse on phones and tablets: native **Android** and **iPhone/iPad** apps built from the same code as the desktop app, with a touch-first layout (bottom tabs, finger-scrubbed charts), on-device progress storage, share-sheet backups and in-app update notices. Every release now ships a signed Android APK and an iOS build alongside the desktop installers.

## Shipped in 0.3.0

The **Engine Room** developer track (modern C++, numerical engines, performance engineering, trading-systems engineering), real C++ execution through Compiler Explorer with an assembly view, a C++ playground, cache, branch-prediction and parallel-speedup labs, Calculus & Linear Algebra and C++ & Systems problem sets, and a Systems & C++ flashcard deck.

## Shipped in 0.2.0

Generating functions and recursions; SQL, C++ and reproducible research; futures curves and roll yield; FX markets; volatility trading; event studies; jumps and Lévy processes; Fourier pricing and the Heston calibration lab; rough volatility; XVA; crypto market structure and AMMs; reinforcement learning for execution; NLP signals; sample interview transcripts and sprint plans; the Probability Gauntlet and Sequences Sprint; card and Fermi market-making modes; Developer, Risk and Sell-side mock interviews; algorithms and markets problem sets; and matplotlib plotting in Python.

## Next: 0.6.0

- Smile dynamics and smile-adjusted Greeks
- Strategy parameter optimisation: grid search, Bayesian optimisation (with a lab) and overfitting guardrails
- Performance attribution and impact-aware portfolio construction
- Market case studies: the 2015 CHF de-pegging, negative rates, the 2021 meme-stock squeeze, the 2022 inflation shock

## Practice & games

- Timed coding-interview track with an in-app judge
- Multi-player style market-making bots with different strategies
- Estimation duel: rapid Fermi questions against the clock

## App features

- Downloadable content packs so new lessons can arrive without reinstalling
- Optional progress sync between devices (desktop ↔ phone)
- App Store / TestFlight and Google Play listings
- Notes and highlights inside lessons
- Offline bundle of the Python runtime
- Signed and notarized builds for macOS; signed Windows installer
- Linux builds (AppImage)
- Localisation

## How releases work

Each release bumps the version, adds a "What's new" entry (shown in-app) and publishes installers through GitHub Actions. New lessons are tagged with the version they were `added` in and get a **NEW** badge.
