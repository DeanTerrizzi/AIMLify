# Contributing to Quantiverse

Thanks for helping Quantiverse grow! Most contributions are **content** — lessons, problems, flashcards and labs — and the formats are designed to be easy to write in plain Markdown.

## Ground rules for content

- **Correct first.** Every formula, number and claim should be checkable. Run the validators (below) and double-check arithmetic in quiz answers.
- **Teach by doing.** Each lesson should include at least one quiz; most should include a lab or exercise.
- **Be honest about uncertainty.** Industry facts (firms, recruiting timelines, interview formats) change — phrase them as illustrative, and prefer primary sources.
- **Escape dollar signs** used as currency: write `\$100`, not `$100` (an unescaped `$` starts math).
- **No math in `##` headings** (headings become the table of contents).

## Lessons

Lessons live at `src/content/lessons/<track>/<module>/NN-slug.md` and are ordered by file name within a module. Tracks and modules are declared in `src/content/curriculum.ts`.

```markdown
---
id: my-lesson-id            # unique and stable — progress is stored against it
title: My Lesson Title
summary: One sentence shown on cards and in search.
minutes: 15
xp: 50
tags: probability, interviews
added: 0.2.0                 # lessons from the newest version get a NEW badge
---

Markdown with inline math $\sigma\sqrt{T}$ and display math:

$$C = S N(d_1) - K e^{-rT} N(d_2)$$
```

A line that holds nothing but `$$ … $$` is rendered as a centred display equation (the renderer expands it into a fenced math block). Use single `$` for math inside a sentence.

### Directives

**Callouts** — variants: `tip`, `note`, `warning`, `key`, `interview`, `example`, `history`, `formula`. An optional title follows the variant.

```markdown
:::callout interview Interview insight
Say your assumptions out loud.
:::
```

**Embedded labs** — any id from `src/widgets/registry.ts`, with optional JSON props:

```markdown
:::widget black-scholes
{"S": 100, "K": 100, "days": 365, "sigma": 0.2, "r": 0.05}
:::
```

**Collapsible sections:**

```markdown
:::reveal Show the derivation
...
:::
```

**Quizzes** — one block can hold several questions:

```markdown
:::quiz
Q: What is $P(A \mid B)$ if $P(A \cap B) = 0.12$ and $P(B) = 0.3$?
= 0.4
E: By definition, $0.12/0.3 = 0.4$.

Q: Which are martingales? (Select all that apply.)
+ A symmetric random walk
- A random walk with drift
+ Wealth in a fair game
H: Think about fair games.
E: Fair games are martingales; drifting walks are not.
:::
```

| Line | Meaning |
|---|---|
| `Q:` | Starts a question (the prompt may continue on following lines) |
| `+ ` / `- ` | Correct / incorrect choice (several `+` lines make it multi-select) |
| `= value` | Numeric answer. Accepts expressions like `1/6`, `e^-1`, `sqrt(2)`. Optional tolerance: `= 0.155 ~ 0.001` (absolute) or `= 9.53 ~ 1%` (relative). Default tolerance is 0.5% relative. |
| `H:` | Optional hint |
| `E:` | Explanation shown after answering |

Choices are displayed in a stable shuffled order (numeric choices are sorted; "…of the above" stays last).

**Coding exercises** (Python, run in Pyodide). NumPy and pandas are preloaded; other bundled packages such as `sqlite3` and `matplotlib` load automatically when imported. Figures shown with `plt.show()` appear under the output:

```markdown
:::exercise
id: py-log-returns
title: Log returns
--- prompt
Write `log_returns(prices)` …
--- starter
import numpy as np
def log_returns(prices):
    pass
--- solution
import numpy as np
def log_returns(prices):
    return np.diff(np.log(np.asarray(prices, dtype=float)))
--- tests
r = log_returns([100, 110, 99])
assert len(r) == 2, "There should be one fewer return than prices"
--- hint
`np.diff` and `np.log` are your friends.
:::
```

Tests are plain Python `assert`s with helpful messages; the learner sees the message of the first failing assert. Make sure the **starter fails** and the **solution passes** — `npm run check:exercises` verifies both.

**C++ exercises** add `lang: cpp` to the header. They run on [Compiler Explorer](https://godbolt.org) (GCC 15, `-std=c++23 -O2`) once the learner has opted in. The `tests` section holds plain statements: the app wraps them in `int main()` after the learner's code and provides two macros, `QV_CHECK(condition, "message")` and `QV_CLOSE(a, b, tolerance, "message")`. A test passes when every check holds. Put every `#include` the tests need in the starter and solution, since tests run inside `main`. `npm run check:exercises` compiles each C++ solution and starter on Compiler Explorer (pass `--skip-cpp` to skip them when offline).

```markdown
:::exercise
id: cpp-clamp
title: Clamp a value
lang: cpp
--- prompt
Implement `clamp01(x)`.
--- starter
double clamp01(double x) { return x; }
--- solution
#include <algorithm>
double clamp01(double x) { return std::min(std::max(x, 0.0), 1.0); }
--- tests
    QV_CLOSE(clamp01(-2.0), 0.0, 1e-12, "negative values clamp to 0");
    QV_CLOSE(clamp01(0.25), 0.25, 1e-12, "values inside the range are unchanged");
:::
```

## Practice problems

Problems live in `src/content/problems/NN-topic.md` (topics are listed in `PROBLEM_TOPICS` in `curriculum.ts`):

```markdown
:::problem
id: two-heads-in-a-row
title: Waiting for Two Heads
difficulty: 2                 # 1 Easy · 2 Medium · 3 Hard · 4 Expert
tags: markov chains, coins
answer: 6                     # numeric answer (expression allowed); omit for open-ended problems
tolerance: 0                  # optional: absolute, or relative like 1%
source: Classic
--- prompt
You flip a fair coin…
--- hint
Define states by your progress.
--- hint
A second, stronger hint.
--- solution
Full worked solution.
:::
```

- **Multiple choice:** add a `--- choices` section with `+`/`-` lines (exactly one `+`).
- **Open-ended** (Fermi, explain-your-reasoning): omit `answer`; learners reveal the solution and self-grade.
- **Coding challenges:** add `--- starter`, `--- reference` (the reference solution code) and `--- tests` sections.

## Flashcards

Decks live in `src/content/flashcards/NN-name.md`:

```markdown
---
id: options
title: Options & Greeks
description: Payoffs, parity, Black–Scholes and the Greeks.
icon: Scale
---

Q: Put–call parity
A: $C - P = S_0e^{-qT} - Ke^{-rT}$.
```

Card progress is keyed on the deck id and the question text, so rewording a question resets that card's schedule.

## Labs

1. Add metadata (id, title, description, category, experiments, related lesson ids) to `src/widgets/registry.ts`.
2. Implement the component in the appropriate `src/widgets/labs/*.tsx` file using `LabFrame`, `Plot` and the chart layers in `src/components/charts.tsx`. Accept a `compact` prop for lesson embedding.
3. Register it in `src/widgets/index.tsx`.

Charts use the categorical palette `SERIES` in fixed order (colour-blind validated), 2px lines, a legend whenever there are two or more series, and a crosshair readout via the `crosshair` prop.

## Before you open a pull request

```bash
npm run typecheck
npm test                    # parses all content, compiles every LaTeX expression, checks quizzes and references
npm run check:exercises     # runs coding exercises in Pyodide
npm run dev                 # look at your lesson in the app
```

Then add a line to `src/content/changelog.md` describing your addition.
