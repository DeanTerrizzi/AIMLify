# Contributing to AIMLify

Thanks for helping AIMLify grow! Most contributions are **content**: lessons, problems, flashcards, exam questions, glossary terms, reading suggestions and labs. The formats are designed to be easy to write in plain Markdown.

## Ground rules for content

- **Correct first.** Every formula, number and claim should be checkable. Run the validators (below) and double-check arithmetic in quiz answers. When you cite a paper, name the authors and year.
- **Teach by doing.** Each lesson should include at least one quiz; most should include a lab or a coding exercise.
- **Be honest about uncertainty.** AI moves fast. Phrase industry facts (companies, hiring processes, hardware specs, model sizes) as illustrative and approximate, and prefer primary sources. Never promise jobs or outcomes.
- **Write in your own words.** Don't paste text from papers, books, courses or documentation. Books and courses can be suggested as further reading (see [Go deeper reading](#go-deeper-reading)), but their text, figures, exercises and code stay out. Use synthetic or openly licensed data.
- **Escape dollar signs** used as currency: write `\$100`, not `$100` (an unescaped `$` starts math). This applies inside exercise test messages too.
- **No maths in `##` headings** (headings become the table of contents).
- **Fit a phone screen.** Everything must fit a 360-pixel-wide phone, the most common Android width. `npm run check:phone` opens every page at that size and fails on formulas, text, buttons and input tips that don't fit. Split long display formulas over rows with `\begin{aligned}`, or move side conditions into the text. Turn a long formula inside a sentence into a display formula. A display formula inside a bullet list breaks the list, so write those bullets as paragraphs. Code blocks in an exercise prompt scroll sideways past about 36 characters, so keep those lines short.

## Lessons

Lessons live at `src/content/lessons/<track>/<module>/NN-slug.md` and are ordered by file name within a module. Tracks and modules are declared in `src/content/curriculum.ts`.

```markdown
---
id: my-lesson-id            # unique and stable: progress is stored against it
title: My Lesson Title
summary: One sentence shown on cards and in search.
minutes: 15
xp: 80
tags: attention, transformers
added: 0.7.0                 # the next release; its lessons get a NEW badge
---

Markdown with inline math $\text{softmax}(QK^\top/\sqrt{d})$ and display math:

$$\mathcal L = -\sum_k y_k \log p_k$$
```

A line that holds nothing but `$$ … $$` is rendered as a centred display equation. Use single `$` for maths inside a sentence.

### Directives

**Callouts**: variants `tip`, `note`, `warning`, `key`, `interview`, `example`, `history`, `formula`. An optional title follows the variant.

```markdown
:::callout interview Interview insight
State your assumptions out loud, then quantify them.
:::
```

**Embedded labs**: any id from `src/widgets/registry.ts`, with optional JSON props:

```markdown
:::widget nn-playground
{"dataset": "moons", "layers": 2, "width": 8, "activation": "relu", "lr": 0.1}
:::
```

**Collapsible sections:**

```markdown
:::reveal Show the derivation
...
:::
```

**Quizzes**: one block can hold several questions:

```markdown
:::quiz
Q: Token probabilities are 0.6, 0.25, 0.1 and 0.05. How many tokens does top-p = 0.8 keep?
= 2
E: 0.6 alone is below 0.8; 0.6 + 0.25 = 0.85 reaches it.

Q: Which reduce overfitting? (Select all that apply.)
+ More training data
+ Weight decay
- A larger learning rate
H: Think about variance.
E: More data and regularisation reduce variance.
:::
```

| Line | Meaning |
|---|---|
| `Q:` | Starts a question (the prompt may continue on following lines) |
| `+ ` / `- ` | Correct / incorrect choice (several `+` lines make it multi-select) |
| `= value` | Numeric answer. Accepts expressions like `1/6`, `e^-1`, `sqrt(2)`, `12*1024^2`. Optional tolerance: `= 0.155 ~ 0.001` (absolute) or `= 9.53 ~ 1%` (relative). Default tolerance is 0.5% relative. |
| `H:` | Optional hint |
| `E:` | Explanation shown after answering |

Choices are displayed in a stable shuffled order (numeric choices are sorted; "…of the above" stays last).

**Don't let the right choice give itself away.** It's easy to make it the longest, because it carries the careful wording. Keep it short and put the detail in the explanation, and give the wrong choices specific, plausible reasons. They still have to be definitely wrong. A test fails if always picking the longest (or the shortest) choice beats guessing in an exam, in the problems or in a track's quizzes.

**Coding exercises** (Python, run in Pyodide). NumPy and pandas are preloaded; other bundled packages such as scikit-learn, SciPy, `sqlite3` and matplotlib load automatically when imported. PyTorch isn't available in the browser: link a Colab notebook in `notebooks/` instead. Figures shown with `plt.show()` appear under the output.

```markdown
:::exercise
id: nn-relu
title: ReLU and its gradient
--- prompt
Write `relu(x)` and `relu_grad(x)` for NumPy arrays.
--- starter
import numpy as np
def relu(x):
    pass
def relu_grad(x):
    pass
--- solution
import numpy as np
def relu(x):
    return np.maximum(x, 0)
def relu_grad(x):
    return (np.asarray(x) > 0).astype(float)
--- tests
import numpy as np
assert np.allclose(relu([-1.0, 2.0]), [0.0, 2.0]), "Negative inputs become 0"
assert np.allclose(relu_grad([-1.0, 2.0]), [0.0, 1.0]), "The gradient is 1 where the input is positive"
--- hint
`np.maximum` works element-wise.
:::
```

Tests are plain Python `assert`s with helpful messages; the learner sees the message of the first failing assert. Make sure the **starter fails** and the **solution passes**: `npm run check:exercises` verifies both. Use fixed random seeds so tests are deterministic, and keep runtimes to a few seconds.

Good tests also reject answers that are nearly right. `npm run check:wrong-answers -- --only=my-exercise-id` makes small mistakes in your solution, one at a time (`max` instead of `min`, the wrong axis, a skipped line), and lists the ones your tests let through. Some do no harm, because the code still gives the right answer. For the others, add a check: usually one more small example with uneven numbers, worked out by hand. Symmetric examples (square matrices, equal weights, a single row) hide the most mistakes. It needs [uv](https://docs.astral.sh/uv/).

## Practice problems

Problems live in `src/content/problems/NN-topic.md` (topics are listed in `PROBLEM_TOPICS` in `curriculum.ts`):

```markdown
:::problem
id: napkin-70b-weights
title: Weights of a 70B Model
difficulty: 1                 # 1 Easy · 2 Medium · 3 Hard · 4 Expert
tags: memory, inference
answer: 140                   # numeric answer (expression allowed); omit for open-ended problems
tolerance: 1%                 # optional: absolute, or relative like 1%
source: AIMLify
--- prompt
How many gigabytes do the weights of a 70-billion-parameter model take in 16-bit precision?
--- hint
16 bits is 2 bytes per parameter.
--- solution
Full worked solution.
:::
```

- **Multiple choice:** add a `--- choices` section with `+`/`-` lines (exactly one `+`).
- **Open-ended** (explain your reasoning): omit `answer`; learners reveal the solution and self-grade.
- **Coding challenges:** add `--- starter`, `--- reference` (the reference solution code) and `--- tests` sections.
- **AI-assisted challenges:** a coding challenge with `--- assistant` instead of `--- starter`. It holds an AI assistant's plausible first draft, with bugs for the learner to find and fix. They can go in any topic; the `ai-assisted` topic holds general ones.
- **Open design cases:** no `answer` and no `--- choices`. The design rounds of Interview Loops draw them by topic.

Don't put a problem's `title` in quotes: the quotes become part of the title.

Mock interviews draw from numeric and multiple-choice problems of difficulty 1 to 3, so keep each topic stocked with gradable questions. A new topic needs an entry in `PROBLEM_TOPICS`. To make it count towards a readiness score, also add it to that role in `ROLE_SPECS` and give it a label in `TOPIC_TITLES`, both in `src/lib/readiness.ts`.

## Flashcards

Decks live in `src/content/flashcards/NN-name.md`:

```markdown
---
id: transformers-llms
title: Transformers & LLMs
description: Attention, positions, scaling and post-training.
icon: MessagesSquare
---

Q: Scaled dot-product attention
A: $\text{softmax}(QK^\top/\sqrt{d_k})\,V$.
```

Card progress is keyed on the deck id and the question text, so rewording a question resets that card's schedule.

## Glossary

Terms live in `src/content/glossary.md`, one entry per term, separated by blank lines:

```markdown
term: Cross-entropy
aka: log loss, negative log-likelihood
lesson: entropy-cross-entropy
The average number of nats needed to encode outcomes drawn from $p$ using a code built for $q$.
```

`aka` (other names, comma-separated, which search also finds) and `lesson` (the id of the lesson that teaches the idea) are optional. Definitions are one short paragraph and may use inline maths. Tests reject duplicate terms and links to lessons that don't exist.

## Go deeper reading

Each module's "Go deeper" list lives in `src/content/readings.ts`, keyed by module id:

```ts
'hl-supervised': [
  { ...ISLP, where: 'Chapters 3 and 4' },
  { title: 'A paper', by: 'Authors (year)', kind: 'paper', url: 'https://arxiv.org/abs/…' },
],
```

`kind` is `book`, `paper`, `course` or `site`. `where` says which chapters, sections or lectures to read. Give a `url` only for resources that are free online, and cite books by author, title and chapter. Books used by several modules are constants at the top of the file.

## Projects

A project is a folder, `src/content/projects/NN-<id>/`, that becomes a GitHub-ready repository. The learner writes real Python files, and real pytest tests check them in the app. There are three kinds, set by `kind` in the front matter:

- **`portfolio`**: a system built in 6 to 8 steps.
- **`replication`**: a published result, re-run at a small scale in 3 to 6 steps. It also needs `paper`, for example `paper: Zhang and others, 2017`. Test each of the paper's claims with checks that could fail, and report honestly when a claim doesn't hold at this scale.
- **`research`**: an original study from question to written paper, in 5 to 8 steps.

```
project.md          front matter, an introduction, and :::writeup sections for the README
steps/NN-name.md    one step each
given/              files the learner starts with and doesn't change (package __init__.py, helpers)
data/               data files, loaded only when the project runs
export/             extra files for the exported repo: README, LICENSE, requirements, CI workflow
reference/          a complete reference solution, used only by scripts/check-projects.mjs
```

`project.md` front matter: `id`, `kind`, `title`, `tagline`, `icon`, `gradient`, `hours`, `roles` (readiness roles it counts for), `requires` (a project whose files are copied in first), `repo` (the default repository name) and `added`, plus an optional `notebook` and `notebook_blurb` for a Colab notebook in `notebooks/` that goes further. Each `:::writeup` section (`id`, `title`, `words`, then `--- prompt`) becomes a part of the learner's README.

A step file:

```markdown
---
id: ops
title: The operations that matter
file: minigrad/ops.py
xp: 80
minutes: 75
---
--- prompt
What to build, in Markdown.
--- starter
The file the learner starts from, with TODOs.
--- hint
A nudge. Repeat "--- hint" for more; the last can be stronger, but never the answer.
--- tests
pytest tests, saved as tests/test_<step id>.py.
```

Steps that produce results add `kind: run`, `run: train.py` and a `timeout` in seconds: the learner runs the script, and the tests check what it wrote to `results/`. Scripts should honour `AIML_QUICK=1` with a shorter run.

In `export/`, a path segment written `dot-github` becomes `.github`, and placeholders are filled in: `{{name}}`, `{{year}}`, `{{date}}`, `{{title}}`, `{{repo}}`, `{{writeup:id}}`, `{{result:path}}`, `{{metric:path:dotted.key}}` and `{{percent:path:key}}`. A metric or percentage may end in `:N` for N decimal places, as in `{{metric:results/verdict.json:slowdown:1}}`.

**Projects give hints, never answers.** Nothing in `reference/` is ever imported by the app. `npm run check:projects` runs every reference solution against its tests in Pyodide, checks that each starter fails, and writes the reference exports to `build/project-exports/`, where CI runs each repo's own tests with regular Python.

## Exams

Each track has one exam in `src/content/exams/NN-track.md`:

```markdown
---
track: input-layer
title: Input Layer exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
What the exam covers.

:::topic foundations il-welcome ML foundations
Q: A question in the quiz format used by lessons.
+ The right answer
- A wrong one
E: Why.
:::
```

The `:::topic` line takes a topic id, the module to revisit, and a title. Every module of the track needs a topic. Papers draw from every topic in proportion to its size, so keep the bank at least twice the paper size, with at least 5 questions per topic and, for exams with coding, at least 3 `:::exercise` tasks in the lesson exercise format, so retakes can vary. Question ids come from their position, so add new questions at the end of a topic.

## Labs

1. Add metadata (id, title, description, category, experiments, related lesson ids) to `src/widgets/registry.ts`.
2. Put any maths in `src/lib/ml/` with unit tests in `tests/`, then implement the component in the appropriate `src/widgets/labs/*.tsx` file using `LabFrame`, `Plot` and the chart layers in `src/components/charts.tsx`. Accept a `compact` prop for lesson embedding.
3. Register it in `src/widgets/index.tsx`.

Charts use the categorical palette `SERIES` in fixed order (colour-blind validated), 2px lines, a legend whenever there are two or more series, and a crosshair readout via the `crosshair` prop. Labs must stay honest: if a simplification changes what the learner would see in a real system, say so in the lab's note.

## Notebooks

Colab notebooks in `notebooks/` run real PyTorch. Keep them free of saved outputs, make them work on a CPU, and respect `AIML_QUICK=1` (smaller models, no downloads) so CI can run them quickly. When run by `scripts/run-notebooks.py`, `AIML_REPO_ROOT` points at the repository, so notebooks can read lessons or project data from it instead of downloading them. See [notebooks/README.md](notebooks/README.md).

## How content is loaded

Lesson metadata, problems, flashcard decks and exams are parsed when the app is built, by `content-plugin.mts`, so the app starts without parsing them. A format problem in one of these files shows up as a warning in the build output, and `npm test` fails on it. Lesson bodies load only when a lesson is opened.

## Python in the app

The Python runtime (Pyodide) and NumPy are part of every build, so exercises run without a connection. The other packages that content uses, such as pandas, are downloaded when they are first needed and then kept on the device; Settings can download them all. If your content imports a package that isn't used anywhere yet, or after upgrading Pyodide, run `node scripts/python-packages.mjs` to update the list in `src/lib/python-packages.json`. A test fails if you forget. `npm run check:offline` checks all of this in the desktop app with the internet cut off.

## The browser version

`npm run build:web` builds the site for GitHub Pages into `dist-web/`. It is the same app plus a service worker (`web/sw.js`, with the list of files that `web-plugin.mts` adds), which keeps what has been opened for offline use and brings in new releases. The page's side of it is `src/lib/web.ts`. Code that only makes sense there goes behind `isWebVersion`.

`npm run check:web` visits the site like a new learner would, in a plain browser window: the first visit, working offline, saving everything, an update, a page left open across an update, and two tabs. `.github/workflows/pages.yml` deploys the site after each release.

## Saved progress

Progress lives in `src/store/progress.ts`, and project code in `src/store/workspace.ts`. A new kind of record needs four things: a starting value in `src/store/initial.ts`, a line in the store's `merge` (older saves don't have the field), a checked reader in `src/lib/backupFormat.ts`, and a rule in `src/lib/combine.ts` for when two devices both have it. The rule has to give the same answer in either order and change nothing the second time, because people import the same file twice; `tests/backup.test.ts` checks that with random progress, so add the field to `randomProgress` there. XP only ever changes through `awardXp`, which also writes it to the ledger of this device and day.

Ids are for good, because progress is stored under them. `tests/old-saves.test.ts` opens progress saved by every released version, and fails if any released id is gone: a renamed lesson, a removed quiz question, a flashcard with a reworded question. Quiz and exam questions are numbered by position, so add new ones at the end and don't change their order, which the test can't see.

## Before you open a pull request

```bash
npm run typecheck
npm test                    # parses all content, compiles every LaTeX expression, checks quizzes and references
npm run check:exercises     # runs coding exercises in Pyodide
npm run check:wrong-answers # lists small mistakes that the exercises' tests don't catch
npm run check:projects      # runs every project's reference solution and tests in Pyodide
npm run check:phone         # opens every page at the size of a small phone and checks that everything fits
npm run check:offline       # runs exercises in the desktop app without a connection
npm run check:web           # tries out the browser version, including offline and updates
npm run check:phone-app     # tries out what only the phone apps do, with a stand-in for Android
npm run dev                 # look at your lesson in the app
```

Then add a line to `src/content/changelog.md` describing your addition.
