---
id: llm-evals
title: Evaluating LLM Systems
summary: Golden datasets, exact match and token F1, LLM-as-judge and its biases, regression testing prompts, online signals, and why evals are the core skill of AI engineering.
minutes: 22
xp: 100
tags: evals, llm, ai engineering, evaluation
---

With a classic model, evaluation is mostly settled: compute accuracy or AUC on a test set. With LLM systems, outputs are free text, many answers can be right, and a prompt change that fixes one case can quietly break ten others. Teams that ship reliable AI products are usually the ones with good **evals**. Writing them is arguably the most valuable skill in AI engineering.

## Start with a golden dataset

Collect representative inputs with known-good outputs, or with criteria a good output must meet:

- **Real traffic**: sampled and anonymised user requests, the best source of realism.
- **Hard cases**: failures you've seen, edge cases and adversarial inputs.
- **Coverage**: every task type, language and user segment you care about.

Start small (50–200 well-chosen examples are often worth more than 10,000 random ones) and grow the set whenever you find a new failure. Treat it as a regression suite.

## Choosing metrics

| Output type | Metric | Notes |
|---|---|---|
| Short factual answers | **Exact match** after normalising (case, punctuation, articles) | Strict; misses paraphrases |
| Extractive answers | **Token F1**: overlap of answer words | Partial credit |
| Classification and routing | Accuracy, precision and recall per class | The classic toolkit applies |
| Code | **Pass rate** of unit tests | Functional correctness beats text similarity |
| Open-ended text | Rubric-based grading by people or an LLM judge | Define the rubric precisely |

Overlap metrics like BLEU and ROUGE correlate poorly with quality for open-ended generation. Use them only where wording should closely match a reference.

## LLM-as-judge

A strong model grading outputs against a rubric scales far better than human review. But judges have known biases: they favour longer answers, answers in the first position (in pairwise comparisons), and outputs from their own model family. Mitigations:

- give the judge a **specific rubric** and ask for a verdict plus a short reason;
- in pairwise comparisons, **swap the order** and average;
- **calibrate** the judge against human labels on a sample, and track the agreement;
- prefer **binary** or narrow-scale criteria ("does the answer cite a source? yes/no") over vague 1–10 scores.

## Evals in the development loop

1. Write the eval before changing the prompt or model.
2. Run it on every change, like unit tests, and look at the **failures**, not just the average.
3. Report **uncertainty**: on 100 examples, a 3-point difference is often noise. Bootstrap the score.
4. After launch, add **online signals**: thumbs up/down, edits, escalations, A/B tests on task completion.

:::callout warning Don't train on your test set
If you iterate on a prompt until it aces the golden set, the set stops measuring generalisation. Keep a held-out slice you look at rarely, and refresh it with new real examples.
:::

:::exercise
id: eval-em-f1
title: Exact match and token F1
--- prompt
Write `normalize(text)`: lowercase, remove punctuation (any character that isn't a letter, digit or whitespace), remove the articles `a`, `an` and `the` as whole words, and collapse whitespace. Then write `exact_match(pred, gold)` (1.0 if the normalised strings are equal, else 0.0) and `token_f1(pred, gold)`: the F1 of the normalised token multisets (count common tokens with multiplicity). If either side normalises to no tokens, F1 is 1.0 when both are empty and 0.0 otherwise.
--- starter
def normalize(text):
    return text

def exact_match(pred, gold):
    return float(pred == gold)

def token_f1(pred, gold):
    return 0.0
--- solution
import re
from collections import Counter

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))

def token_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)
--- tests
assert normalize("The Eiffel Tower!") == "eiffel tower", "Lowercase, drop punctuation and articles"
assert exact_match("the Eiffel tower.", "Eiffel Tower") == 1.0, "Normalisation makes these equal"
assert exact_match("Paris, France", "Paris") == 0.0, "Extra words break exact match"
assert abs(token_f1("Paris, France", "Paris") - 2 / 3) < 1e-12, "precision 1/2, recall 1, F1 2/3"
assert token_f1("the the", "a") == 1.0, "Both normalise to nothing: F1 is 1"
assert abs(token_f1("red red blue", "red blue blue") - 2 / 3) < 1e-12, "Count shared tokens with multiplicity: 2 of 3"
assert abs(token_f1("red red blue", "red red green") - 2 / 3) < 1e-12, "'red' is shared twice, so it counts twice"
assert token_f1("cat", "dog") == 0.0, "Nothing in common scores 0, not an error"
--- hint
Use `re.sub` for punctuation and articles, then `" ".join(text.split())`. For F1, `Counter(p) & Counter(g)` gives the shared tokens with their minimum counts.
:::

:::quiz
Q: Your prompt change raises the golden-set score from 81% to 84% on 100 examples. What should you do before declaring victory?
+ Check whether the change is within the noise
- Ship it; 3 points is a clear win on 100 examples
- Double the temperature, and run both prompts again
E: On 100 examples a 3-point change is often within noise, and it may hide new failures. A bootstrap shows the uncertainty, and reading the examples that changed shows the failures.

Q: Which are known biases of LLM-as-judge evaluation? (Select all that apply.)
+ Preferring longer answers
+ Preferring the answer shown first in pairwise comparisons
+ Preferring outputs from its own model family
- Being unable to read JSON
E: Swapping positions, precise rubrics and calibration against human labels reduce these biases.

Q: For an LLM that writes Python functions, what is the most meaningful metric?
+ The pass rate of unit tests
- BLEU score against a reference solution
- Average output length
E: Many correct programs look different from the reference; tests measure what matters.

Q: Where do the most valuable golden-set examples usually come from?
+ Real user requests and past failures
- Randomly generated strings, which cover inputs that nobody would think of
- The model's own outputs
E: Real traffic and past failures reflect what the system actually faces. Anonymise the requests first.
:::
