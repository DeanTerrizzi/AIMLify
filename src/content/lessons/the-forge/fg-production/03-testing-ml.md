---
id: testing-ml
title: Testing ML Systems
summary: How to test software whose behaviour comes from data. Sanity checks for training code, behavioural tests (minimum functionality, invariance and directional expectations), slice-based evaluation, metamorphic tests, and turning every incident into a regression test.
minutes: 24
xp: 90
tags: production, testing, behavioural testing, slices, evaluation
added: 0.5.0
---

The CI/CD lesson listed three kinds of tests: for code, for data and for the model. This lesson is about writing good ones, particularly for the model, where there's no single right output to compare against.

## Why ML is hard to test

- **No exact oracle.** You can't write `assert predict(x) == y` for every input, because a good model is still sometimes wrong.
- **Failures are silent and statistical.** A bug might cost two points of accuracy without raising any error.
- **Averages hide problems.** A model can improve overall while getting much worse for one group of users.

So ML testing combines software tests with statistical checks and targeted probes of behaviour.

## Sanity checks for training code

Cheap checks that catch most training bugs:

- **Check the starting loss.** With $C$ balanced classes and a softmax output, an untrained model should start near $\ln C$ (2.30 for 10 classes). Much higher means the initialisation is overconfident.
- **Overfit one small batch.** A correct model and training loop can drive the loss on 10 examples to nearly zero. If it can't, something's broken.
- **Fix the seeds** and check that two runs give the same result, so later differences mean something.
- **Check gradients numerically** for any layer or loss you wrote yourself.
- **Beat a trivial baseline**: the majority class, the mean, or yesterday's value.

## Behavioural tests

Instead of only measuring accuracy, test specific **capabilities** directly, as software tests check specific functions. The *CheckList* method (Ribeiro and others, 2020) names three kinds:

- **Minimum functionality tests**: simple cases the model must get right, like unit tests. "I love it" is positive; "I don't love it" isn't.
- **Invariance tests**: changes that *shouldn't* change the output. Swapping a person's name or a city, adding a typo, or using a synonym shouldn't change a sentiment score or a credit decision.
- **Directional expectation tests**: changes that should move the output in a known direction. Adding "Not good." to a review should make it less positive; a higher income shouldn't lower a credit score.

Templates make hundreds of cases cheaply: "The {food} was {adjective}." with lists of foods and adjectives. Each failing case shows you a specific weakness, which an average never does.

## Slice-based evaluation

Compute your metrics for every important **slice** of the data: new and returning users, each country, device, language or product category, and protected groups. A change can help on average and hurt where it matters:

| Slice | Share of traffic | Old model | New model |
|---|---|---|---|
| Returning users | 90% | 91% | 93% |
| New users | 10% | 80% | 70% |
| **Overall** | | **89.9%** | **90.7%** |

The new model wins overall and loses badly on new users, the people you most need to impress. Release gates should check the important slices, not just the total. To find slices you didn't think of, group the errors by feature values and look for clusters.

## Metamorphic tests

When there's no oracle for a single input, test **relations between outputs**:

- Shuffling the order of examples in a batch shouldn't change any one example's prediction. If it does, examples are leaking into each other, for example through batch normalisation left in training mode or a padding bug.
- Duplicating every training example shouldn't change a model that minimises an average loss exactly, such as ordinary least squares.
- For an image model meant to ignore orientation, rotated copies should get the same label.

## Turn incidents into tests

Every bug you find in production becomes a test case in a **golden set** that runs before every release. Make tests reliable: fix the seeds, use tolerances rather than exact values, and keep slow, statistical tests in a separate suite from fast unit tests.

| When | What runs |
|---|---|
| On every commit | Unit tests, shape checks, a tiny training smoke test |
| On every pipeline run | Data tests: schema, ranges, volumes, distributions |
| Before release | Metric gates, slices, behavioural tests, golden set, latency and size |
| In production | Monitoring, shadow runs, canaries |

:::exercise
id: prod-behavioural-tests
title: Behavioural tests for a sentiment model
--- prompt
A model here is a function from text to the probability that it's positive. Write three test helpers:

- `mft_failures(model, cases)`: `cases` is a list of `(text, label)` pairs with label 1 for positive and 0 for negative. Return the texts whose predicted label (1 when the probability is at least 0.5) is wrong.
- `invariance_failures(model, texts, perturb, tol=0.1)`: return the texts whose probability changes by **more than** `tol` when `perturb(text)` is applied.
- `directional_failures(model, texts, perturb, direction)`: `direction` is +1 if the probability should rise and −1 if it should fall. Return the texts where it moves the wrong way **or doesn't move at all**.

Return texts in their original order. The tests run your helpers on a small word-list model with some planted flaws.
--- starter
def mft_failures(model, cases):
    return []


def invariance_failures(model, texts, perturb, tol=0.1):
    return []


def directional_failures(model, texts, perturb, direction):
    return []
--- solution
def mft_failures(model, cases):
    return [text for text, label in cases if (model(text) >= 0.5) != bool(label)]


def invariance_failures(model, texts, perturb, tol=0.1):
    return [t for t in texts if abs(model(perturb(t)) - model(t)) > tol]


def directional_failures(model, texts, perturb, direction):
    return [t for t in texts if (model(perturb(t)) - model(t)) * direction <= 0]
--- tests
import math

def toy_model(text):
    words = text.lower().replace(".", " ").replace("!", " ").split()
    weights = {"love": 2, "great": 1.5, "good": 1, "fine": 0.3, "bad": -1.5, "awful": -2, "hate": -2, "maria": -0.8}
    score, negate = 0.0, False
    for w in words:
        if w == "not":
            negate = True
            continue
        s = weights.get(w, 0)
        score += -s if negate else s
        negate = False
    return 1 / (1 + math.exp(-score))

cases = [("I love it", 1), ("This is awful", 0), ("Not good", 0), ("I don't love it", 0), ("Not bad at all", 1)]
assert mft_failures(toy_model, cases) == ["I don't love it"], "The model ignores \"don't\", so that case should be the only failure"
texts = ["John said the food was good", "John thought it was fine", "John had a bad day"]
swap = lambda t: t.replace("John", "Maria")
assert invariance_failures(toy_model, texts, swap) == texts[:2], "Swapping the name shifts the first two predictions by more than 0.1"
assert invariance_failures(toy_model, texts, swap, tol=0.05) == texts, "With a tighter tolerance all three fail"
assert invariance_failures(toy_model, texts, lambda t: t) == [], "An identity perturbation never fails"
reviews = ["The service was good", "The room was fine", "Lunch was bad"]
assert directional_failures(toy_model, reviews, lambda t: t + ". Not good.", -1) == [], "Adding \"Not good.\" lowers every score"
assert directional_failures(toy_model, reviews, lambda t: t + ". Not very good.", -1) == reviews, "The model only negates the next word, so \"Not very good.\" raises every score"
assert directional_failures(toy_model, ["Great"], lambda t: t, 1) == ["Great"], "No movement counts as a failure"
assert mft_failures(toy_model, [("It was fine", 1), ("It was", 1), ("It was", 0)]) == ["It was"], "Probabilities of 0.57 and exactly 0.5 both count as positive"
--- hint
Compare `model(perturb(t))` with `model(t)`. For the directional test, multiply the change by `direction`: anything less than or equal to zero is a failure.
:::

:::quiz
Q: A 10-class classifier with a softmax output starts training at a loss of about 6.9. What starting loss would you expect from a well-initialised model?
= 2.303 ~ 1%
E: ln 10 ≈ 2.30. A much higher starting loss means the untrained model is confidently wrong, usually an initialisation or scaling bug.

Q: "Changing the applicant's name must not change the credit decision." What kind of test is this?
+ An invariance test
- A minimum functionality test
- A directional expectation test
- A load test
E: The output should stay the same under a change that shouldn't matter.

Q: Which of these suggest a slice-based release gate is needed? (Select all that apply.)
+ The new model improves accuracy overall but falls 10 points for new users
+ Errors cluster in one language your product just launched in
- The training loss curve is noisy
- The model file is larger than before
E: Averages hide regressions on segments; gates should check the important slices.

Q: Predictions change when you shuffle the order of examples within a batch. What does that suggest?
+ The examples are leaking into each other
- The model is well regularised, by the noise of batches
- The random seed is fixed, so the order matters more
- Nothing: predictions always vary with batch order
E: Each example's prediction should depend only on that example. Common causes are batch normalisation in training mode and a padding bug.
:::
