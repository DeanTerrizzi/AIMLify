## Version 0.5.0 — Signal & Noise 📡

Twelve hands-on lessons on research data, financial machine learning, and rates and credit in code, with four new labs.

**Engine Room: Research Data Engineering**

- **Cleaning Market Data:** corporate-action adjustment factors, survivorship and the security master, robust bad-tick filters, arbitrage checks for options data, missing data and trading calendars.
- **Sampling Bars from Ticks:** why time bars mislead, tick, volume and dollar bars, imbalance bars, the CUSUM event filter, and a streaming dollar-bar builder in C++.
- **Storing and Querying Ticks:** Parquet from the inside, delta, zigzag and varint encoding, partitioning, as-of joins and point-in-time (bitemporal) data.

**Deep Space: Financial ML, Hands-On**

- **Fractional Differentiation:** keep memory while making prices stationary, and find the smallest *d* that passes a unit-root test.
- **Sample Weights & the Sequential Bootstrap:** concurrency, uniqueness, return attribution and time decay for overlapping labels.
- **Purged & Combinatorial Cross-Validation in Code:** purged k-fold with an embargo, and CPCV's distribution of backtest paths.
- **Feature Importance & Bet Sizing:** permutation importance, substitution effects and clustered importance, then position sizes from probabilities.

**Deep Space: Rates & Credit in Code**

- **Building a SOFR Curve:** instruments and conventions, bootstrapping with a root finder, interpolation and forwards, meeting dates, turns and futures convexity.
- **Caps, Floors & Swaptions with Normal Vols:** Bachelier pricing, caplets on compounded SOFR, parity, Greeks and implied normal volatility.
- **Bermudan Swaptions by Least-Squares Monte Carlo:** Hull–White with closed-form bond prices, Longstaff–Schwartz in code, calibration and bias.
- **CDS Pricing & Survival Curves** and **Cross-Currency Swaps & the Basis:** the standard CDS contract, hazard-rate bootstrapping and upfronts; constant and resettable notionals, collateral-consistent discounting and the basis curve.

**New labs**

- **Bars from Ticks:** cut one trade stream into time, tick, volume and dollar bars and compare their returns.
- **Fractional Differentiation:** dial *d* and watch stationarity and memory trade off.
- **Cross-Validation Leakage:** shuffled k-fold "finds" skill in pure noise; purging brings it back to 50%.
- **SOFR Curve Builder:** compare interpolation methods by their forward rates, and see how far a one-quote bump spreads.

**Practice**

- 27 new problems on data engineering, financial ML, rates, credit and FX, including 3 coding challenges, and 18 new coding exercises inside the lessons.
- Two new flashcard decks: Research Data & Financial ML, and Rates & Credit in Code.

**Everywhere**

- After an update, a short card shows what's new, with a button that takes you straight to the new lessons. Small bug-fix updates just get a quiet note.
- New labs and practice problems now carry a **NEW** badge, like new lessons.

**Phones and tablets**

- A row of code keys (Tab, brackets, operators, cursor keys and undo) appears above the on-screen keyboard while you write code, and the tab bar steps aside while you type.
- Fixed a rare case on Android where the app kept a hidden copy of itself running after the system restarted its screen.

---

## Version 0.4.1 — Fixes & avatars 🧑‍🚀

**Make it yours**

- About 60 avatars to choose from, in four groups (space, people, animals and fun), with skin tones for people. Change yours any time in Settings, where you can now also update your experience level.

**Fixes**

- Your choices during setup (experience, dream role and daily goal) now show which one is selected. They were being saved, but a styling bug hid the highlight on every platform. The same bug hid a few other highlights, such as the green border on solved problems.
- Labs now count as explored, and give their XP, only once you actually use them, not as soon as a lesson containing one opens.

---

## Version 0.4.0 — Pocket Universe 📱

Quantiverse now runs on phones and tablets.

**iOS and Android apps**

- Native apps for **Android phones and tablets** (Android 7+) and **iPhone and iPad** (iOS 15+), built from the same lessons, labs, games and practice problems as the desktop app.
- A layout designed for touch: a bottom tab bar on phones, a "More" menu, labs that put the chart first, and charts you can scrub with a finger.
- Python runs on your phone too, and C++ exercises compile on Compiler Explorer just like on the desktop.
- Your progress is saved on the device, protected against the system clearing web storage. Back it up or move it between devices with the share sheet in Settings.
- The apps tell you when a new version is out, and have their own icons and launch screens.

**Everywhere**

- If the app ever fails to start, it now shows the error instead of a blank screen.

---

## Version 0.3.0 — Engine Room ⚙️

A new track for programmers who want to become quant developers, and real C++ in the app.

**The Engine Room: a new developer track**

- **Modern C++ for Quant Libraries:** Modern C++ Essentials, Designing a Pricing Library, Generic Programming & Automatic Differentiation, and Linear Algebra in Code.
- **Numerical Engines:** Building a Monte Carlo Engine, Tree Engines in Practice, Root Finding & Calibration Engines, and Verifying Numerical Code.
- **Performance Engineering:** The Memory Hierarchy, Inside the CPU (pipelines, branches and ILP), Parallelism (SIMD, multicore and GPUs), and Concurrency for Low-Latency Systems.
- **Trading Systems Engineering:** Anatomy of a Trading System, Market Data Engineering, Designing a Backtesting Engine, and Production Engineering.

**Real C++, built in**

- C++ exercises are compiled and run on **Compiler Explorer** (godbolt.org) with GCC 15 and C++23, with an assembly view to see what the compiler generates. The app asks once before any code is sent, and the setting lives in Settings.
- A new **C++ Playground** lab with examples covering C++23 basics, Black–Scholes, Monte Carlo, cache effects, branch prediction and automatic Greeks.
- 12 C++ exercises with hidden tests, from parsing trades with `std::expected` to a lock-free queue tested with real threads.

**New labs**

- **Cache Simulator:** strides, working sets, matrix walks and data layouts on a simulated CPU cache.
- **Branch Predictor:** classic predictors against real data patterns, and when branchless code wins.
- **Parallel Speedup & False Sharing:** Amdahl, Gustafson, coordination costs, and padding counters apart.

**Practice**

- 42 new problems, including two new topics, **Calculus & Linear Algebra** and **C++ & Systems**, plus algorithm puzzles and five new coding challenges (one in C++).
- A new flashcard deck: Systems & C++ for Quant Devs.
- The Developer mock interview now draws on systems and maths questions.

**Fixes and polish**

- A new achievement for completing the Engine Room.
- The reading list credits the new reference books behind this release.

---

## Version 0.2.0 — Escape Velocity 🌠

The first big content drop: 17 new lessons, 5 new labs, 2 new games and 37 new problems.

**New lessons**

- **Launchpad:** Recursions & Generating Functions, plus a new module, **The Engineer’s Toolkit**: SQL for Quants (with a real SQLite database), C++ for Quants, and Git, Tests & Reproducible Research.
- **Orbit:** Futures Curves, Carry & Roll Yield · FX Markets · Trading Volatility (straddles, variance swaps, the VIX, dispersion) · Event Studies & Abnormal Returns.
- **Deep Space:** Jumps & Lévy Processes · Fourier Pricing & the Heston Model · Rough Volatility · Counterparty Risk & XVA · Crypto Market Structure & DeFi · Reinforcement Learning for Trading · Text as Data: NLP Signals.
- **Mission Control:** Three Full Sample Interviews (trader, researcher, developer) and Interview Sprint Plans.

**New labs**

- **Heston Smile Studio:** Fourier pricing, smiles, term structures and risk-neutral densities, with animated calibration to market skews.
- **Rough Volatility Explorer:** fractional Brownian motion, Hurst estimation and the power-law skew.
- **Q-Learning Execution Agent:** train an RL agent and check it against the exact dynamic-programming optimum.
- **Futures Curve & Roll Yield:** cost of carry, contango, backwardation and seasonality.
- **AMM & Impermanent Loss:** constant-product swaps, price impact and LP economics.

**Interview prep**

- **Probability Gauntlet:** rapid-fire probability with lives, a timer and streak multipliers.
- **Sequences Sprint:** online-assessment-style number pattern drills.
- The **Market-Making Game** now has dice, cards and Fermi-estimate modes.
- **Mock Interviews** come in Developer, Risk and Sell-side flavours too.

**Practice**

- 37 new problems, including two new topics, **Algorithms & CS** and **Markets & Products**, plus seven new coding challenges (sliding-window max, running median, LRU cache and more).
- Two new flashcard decks: Markets & Volatility Trading, and Advanced Models & Frontiers.

**Python**

- **matplotlib plotting** in exercises and the sandbox: call `plt.show()` and your figures appear under the output.
- 27 new coding exercises and challenges, all with hidden tests.

**Motivation**

- Two new achievements for the new drills.

---

## Version 0.1.0 — Liftoff 🚀

The first public release of Quantiverse.

**Curriculum**

- Four tracks: **Launchpad** (beginner), **Orbit** (intermediate), **Deep Space** (advanced) and **Mission Control** (career).
- Interactive lessons with math, worked examples, callouts, embedded labs, quizzes and Python coding exercises.

**Practice**

- The **Practice Arena**: interview-grade problems across probability, expected value, brainteasers, statistics, derivatives, stochastic calculus, portfolio & risk, Fermi estimation and coding.
- A new **daily challenge** every day.

**Labs**

- Interactive simulations from the law of large numbers to Avellaneda–Stoikov market making, Almgren–Chriss execution and backtest overfitting.
- A built-in **Python sandbox** with NumPy and pandas.

**Interview prep**

- **Mental Math Sprint** (80-in-8, blitz and zen modes), a **Market-Making Game** with informed traders, and timed **Mock Interviews**.

**Motivation**

- XP, levels and ranks, daily goals, streaks, 30 achievements, spaced-repetition flashcards, light and dark themes.

---

Have an idea for a lesson, lab or problem? Open an issue on GitHub — Quantiverse grows with every release.
