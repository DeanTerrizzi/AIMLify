---
id: benchmarks-contamination
title: Benchmarks, Leaderboards and Contamination
summary: What benchmark numbers do and don't tell you. Saturation and Goodhart's law, test-set contamination and how to detect it, human-preference arenas and Elo ratings, LLM judges, and evaluation hygiene.
minutes: 22
xp: 100
tags: benchmarks, evaluation, contamination, leaderboards, research
---

Benchmarks drive the field: ImageNet shaped a decade of computer vision, and every new language model arrives with a table of scores. But a benchmark is a proxy, and as soon as a community optimises a proxy hard, it stops measuring what it was meant to. Reading benchmark claims sceptically, and building trustworthy evaluations yourself, is a core research and AI-engineering skill.

## Saturation and Goodhart's law

"When a measure becomes a target, it ceases to be a good measure." Benchmarks follow a familiar life cycle: released as hard, climbed steadily, then **saturated**, with top scores near the ceiling set by label errors and ambiguous questions. Widely used LLM benchmarks such as MMLU (broad knowledge) and GSM8K (grade-school maths) saturated within a few years, prompting harder successors. When a benchmark nears saturation, remaining differences mostly reflect noise and quirks of the test.

## Contamination

Language models are pretrained on huge web scrapes, and benchmark questions (and their answers) are on the web. If test items appear in the training data, a high score may reflect **memorisation** rather than ability. Evidence and detection methods:

- **n-gram overlap**: check what fraction of each test item's word sequences appear in the training corpus. The GPT-3 paper used 13-gram overlap to flag potentially contaminated examples, then compared scores on clean versus flagged subsets.
- **Rephrased or fresh variants**: Zhang et al. (2024) wrote GSM1k, a new set of problems in the style of GSM8K, and found some models scored noticeably worse on it, a sign of overfitting to the original.
- **Memorisation probes**: can the model complete a test question verbatim, or reproduce its exact answer options in order?
- **Canary strings**: some benchmarks embed a unique random string so data builders can filter the files out and researchers can test whether a model has seen them.
- **Time-based splits**: "live" benchmarks such as LiveCodeBench use problems published after a model's training cutoff.

## Human preference arenas

For open-ended chat, there's no answer key. **Arena** (called Chatbot Arena, then LMArena, until 2026) shows users two anonymous models' answers to their own prompt and asks which is better, then fits a **Bradley–Terry** model (closely related to Elo ratings in chess) to millions of votes. It measures what people prefer, which is valuable, but it rewards style and length as well as substance, and users' prompts aren't a representative sample of real workloads. Rankings can also be gamed. A 2025 study called "The Leaderboard Illusion" reported that a few companies had tested many private versions and published only their best one, which inflates a score through luck alone. The site's operators disputed parts of the study.

## LLM judges

Using a strong model to grade outputs scales cheaply, but judges are biased towards the first-shown answer, towards longer answers, and towards outputs resembling their own. Mitigations: swap answer order and average, use clear rubrics and reference answers, calibrate the judge against human labels, and report the agreement rate (the LLM evals lesson in The Forge covers this in depth).

## Evaluation hygiene

- **Report the setup**: prompt format, number of examples in the prompt, decoding settings, answer extraction method. Small changes move scores by several points.
- **Report uncertainty**: a benchmark with 500 questions has a standard error of about 2 points at 50% accuracy.
- **Keep a private held-out set** that never leaves your organisation, for decisions that matter.
- **Evaluate what you'll deploy**: the benchmark is a proxy; your own task-specific evaluation set is the real test.

:::exercise
id: research-contamination
title: An n-gram contamination check
--- prompt
Write `ngrams(text, n)` returning the **set** of word n-grams (as tuples) in a text, after lowercasing and keeping only runs of letters and digits (`re.findall(r"[a-z0-9]+", text.lower())`). Then write `contamination(item, corpus_ngrams, n)`, the fraction of the item's n-grams found in the corpus set (0.0 if the item has no n-grams), and `flag(items, corpus_texts, n=8, threshold=0.5)`, returning a list of booleans marking items whose contamination is at least the threshold.
--- starter
import re

def ngrams(text, n):
    return set()

def contamination(item, corpus_ngrams, n):
    return 0.0

def flag(items, corpus_texts, n=8, threshold=0.5):
    return [False for _ in items]
--- solution
import re

def ngrams(text, n):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}

def contamination(item, corpus_ngrams, n):
    g = ngrams(item, n)
    return len(g & corpus_ngrams) / len(g) if g else 0.0

def flag(items, corpus_texts, n=8, threshold=0.5):
    corpus = set()
    for text in corpus_texts:
        corpus |= ngrams(text, n)
    return [contamination(item, corpus, n) >= threshold for item in items]
--- tests
assert ngrams("The cat sat.", 2) == {("the", "cat"), ("cat", "sat")}, "Lowercase, strip punctuation and build word bigrams"
assert ngrams("too short", 3) == set(), "Fewer words than n gives no n-grams"
corpus = ["Web page: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?"]
items = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "In April, Maria gave 48 stickers to classmates; in May she handed out half that number. What was her total?",
    "natalia SOLD clips to 48 of her friends in april -- and then she sold half as many clips in may!",
]
assert flag(items, corpus, n=8) == [True, False, True], "Flag the near-copy and the reformatted copy, not the paraphrase"
big = set()
for c in corpus:
    big |= ngrams(c, 8)
assert contamination(items[1], big, 8) == 0.0, "A genuine paraphrase shares no 8-grams"
assert contamination(items[2], big, 8) == 1.0, "Case and punctuation changes don't hide a copy"
assert contamination("short item", big, 8) == 0.0, "Items shorter than n are scored 0"
--- hint
Build n-grams with a set comprehension over `range(len(toks) − n + 1)`. Contamination is `len(item_ngrams & corpus_ngrams) / len(item_ngrams)`. Union all the corpus texts' n-grams into one set before scoring the items.
:::

:::quiz
Q: What is benchmark contamination?
+ Test items appearing in a model's training data
- Label errors in the benchmark, which lower the scores of the best models
- Running a benchmark with the wrong prompts
E: Scores can then reflect memorisation. Web-scale pretraining makes it hard to rule out.

Q: Some models scored noticeably lower on GSM1k, a fresh set in GSM8K's style. What does that suggest?
+ Some overfitting to the original benchmark
- The new problems were mislabelled by their authors
- The models improved between the two evaluations
E: Similar difficulty but lower scores points to memorisation or benchmark-specific tuning.

Q: A benchmark has 400 questions and a model scores about 50%. Roughly what is the standard error of its accuracy, in percentage points?
= 100*sqrt(0.25/400) ~ 0.3
E: sqrt(p(1 − p)/n) = sqrt(0.25/400) = 0.025, i.e. 2.5 points: differences of a point or two are noise.

Q: Which biases are LLM judges known to show? (Select all that apply.)
+ Preferring the answer shown first
+ Preferring longer answers
- Always preferring the shortest answer
E: Swapping order, rubrics and human calibration help.
:::
