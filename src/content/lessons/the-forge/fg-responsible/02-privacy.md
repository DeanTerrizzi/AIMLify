---
id: privacy
title: Privacy and Differential Privacy
summary: What data, models and their outputs can reveal about individuals, and how to limit it. Why anonymisation fails, how models leak, differential privacy and the Laplace mechanism, privacy budgets, central and local privacy, DP-SGD, federated learning, and everyday privacy practice.
minutes: 26
xp: 95
tags: responsible ai, privacy, differential privacy, federated learning
added: 0.5.0
---

Machine learning runs on data about people. Privacy is about what someone could learn about any one of them: from the data, from a trained model, or from the model's outputs.

## Removing names isn't anonymisation

Ordinary attributes are often unique in combination. In the late 1990s, a researcher re-identified a US state governor's hospital records by linking "anonymised" health data with a public voter list on ZIP code, date of birth and sex, and later estimated that those three attributes alone identify most people in the US. Others re-identified users in an "anonymised" film-ratings dataset by matching it with public reviews.

**k-anonymity** generalises data (ages into bands, postcodes into regions) until every record matches at least k − 1 others. It helps, but it fails when everyone in a group shares the same sensitive value, or when an attacker has outside knowledge, and it degrades the data.

## Models leak too

- **Membership inference**: overfitted models behave differently on their training examples, which can reveal whether a person's record was used.
- **Memorisation**: large language models can reproduce rare strings from their training data verbatim, such as contact details that appeared once on the web.
- **Gradient and embedding leakage**: in some settings, shared gradients or embeddings can be inverted to recover inputs.

## Differential privacy

**Differential privacy** (DP) is a mathematical guarantee about an algorithm, not a property of a dataset. A randomised algorithm $M$ is $\varepsilon$-differentially private if, for any two datasets $D$ and $D'$ that differ in one person's data, and any set of outputs $S$,

$$\Pr[M(D) \in S] \le e^{\varepsilon} \Pr[M(D') \in S].$$

Whatever is released would have been almost as likely without you, so it can't reveal much about you specifically: an observer's odds about you can change by at most a factor of $e^{\varepsilon}$. Smaller $\varepsilon$ is stronger privacy. Values up to about 1 are considered strong, and deployments sometimes use larger ones. The relaxed version, $(\varepsilon, \delta)$-DP, also allows a tiny probability $\delta$ of failure, which should be far smaller than $1/n$.

DP protects individuals, not populations. It still lets you learn that smokers get lung cancer more often; that's the point of statistics. It prevents learning whether *you* smoke.

## The Laplace mechanism

The **sensitivity** $\Delta$ of a query is the most that one person can change its answer. Add noise from a Laplace distribution with scale $\Delta / \varepsilon$:

- A **count** ("how many people have the condition?") has sensitivity 1, so the noise scale is $1/\varepsilon$, whatever the size of the dataset.
- A **mean** of values clipped to $[\ell, h]$ over $n$ people has sensitivity $(h - \ell)/n$.

**Clipping is essential**: without bounds, one extreme value could move a mean arbitrarily far, and no finite noise would hide it. The **Gaussian mechanism**, adding normal noise, gives $(\varepsilon, \delta)$-DP and is common in machine learning.

## The privacy budget

- **Composition**: answering $k$ queries at $\varepsilon$ each costs at most $k\varepsilon$ in total. Careful accounting methods show the cost grows more slowly, roughly with $\sqrt{k}$, when there are many queries. Either way, treat $\varepsilon$ as a **budget**: every release spends some, and when it's gone, you stop.
- **Post-processing**: anything computed from a DP output, without going back to the data, is still DP with the same $\varepsilon$. Rounding or clipping noisy answers costs nothing.

## Central or local?

In **central DP** a trusted curator holds the raw data and adds noise to the results. In **local DP** nobody is trusted: each person randomises their own data before sending it.

The oldest local method is **randomised response**, designed for sensitive survey questions: each person answers truthfully with probability $p$, and otherwise reports the result of a coin flip. Any single answer is deniable, yet the overall rate can be estimated. Variants have been used to collect browser and phone usage statistics. The cost is accuracy: every person's answer carries its own noise, so local DP needs far more people for the same precision. The US Census Bureau used central DP for the 2020 census.

:::widget privacy
:::

## Training models privately

**DP-SGD** makes gradient descent differentially private:

1. compute each example's gradient separately and **clip** it to a maximum norm $C$, bounding any one person's influence;
2. **add Gaussian noise** with standard deviation $\sigma C$ to the sum of the batch's gradients;
3. track the total privacy cost over all training steps with a privacy **accountant**.

It costs accuracy, especially for rare groups and unusual examples, which are exactly the ones the clipping and noise drown out. It also costs compute, because per-example gradients are expensive. Fine-tuning a model pretrained on public data with DP works much better than training privately from scratch.

## Federated learning

**Federated learning** trains on data that stays on users' devices: each device trains on its own data and sends only a model update, and a server averages the updates. It isn't private by itself, because updates can leak information about the data they came from. It's usually combined with **secure aggregation**, so the server sees only the sum of many updates, and with DP noise. It also brings its own challenges: data differs between devices, devices drop out, and communication is slow.

## Everyday privacy practice

- **Collect only what you need**, and delete it on a schedule.
- **Restrict and log access** to personal data.
- **Scrub personal data from logs and prompts**, including prompts sent to third-party model APIs.
- **Plan for deletion requests.** Removing one person's influence from a trained model ("machine unlearning") is hard; often the practical answer is retraining without their data.
- **Know the law.** Data-protection laws such as the GDPR give people rights over their data and limit what you may do with it. Involve privacy experts early.

:::exercise
id: rai-dp-basics
title: A private mean and randomised response
--- prompt
Write three functions:

- `private_mean(values, lo, hi, epsilon, rng)`: clip each value into [lo, hi], take the mean, and add Laplace noise `rng.laplace(0, scale)` with scale = (hi − lo) / (n · epsilon). Clipping bounds how much one person can move the mean: by at most (hi − lo) / n.
- `rr_epsilon(p)`: the ε of randomised response in which each person answers truthfully with probability p and otherwise reports a fair coin flip: ln((1 + p) / (1 − p)).
- `rr_estimate(yes_share, p)`: an unbiased estimate of the true share of "yes", found by solving yes_share = p · true + (1 − p) / 2.
--- starter
import numpy as np

def private_mean(values, lo, hi, epsilon, rng):
    return float(np.mean(values))


def rr_epsilon(p):
    return p


def rr_estimate(yes_share, p):
    return yes_share
--- solution
import numpy as np

def private_mean(values, lo, hi, epsilon, rng):
    x = np.clip(np.asarray(values, dtype=float), lo, hi)
    scale = (hi - lo) / (len(x) * epsilon)
    return float(x.mean() + rng.laplace(0, scale))


def rr_epsilon(p):
    return float(np.log((1 + p) / (1 - p)))


def rr_estimate(yes_share, p):
    return (yes_share - (1 - p) / 2) / p
--- tests
import numpy as np
rng = np.random.default_rng(0)
vals = [10, 20, 30, 1000]
outs = np.array([private_mean(vals, 0, 100, 1.0, rng) for _ in range(20000)])
assert abs(outs.mean() - 40) < 1.0, f"Average release {outs.mean():.1f}: clip to [lo, hi] first, so the outlier counts as 100 and the mean is 40"
assert abs(outs.std() - 25 * np.sqrt(2)) < 0.05 * 25 * np.sqrt(2), f"Spread {outs.std():.1f}: the Laplace scale should be (hi − lo) / (n · ε) = 25"
assert len(set(np.round(outs[:10], 6))) == 10, "Each release should draw fresh noise"
assert abs(rr_epsilon(0.5) - np.log(3)) < 1e-12
assert rr_epsilon(0) == 0, "Answers that are pure coin flips reveal nothing: ε = 0"
p = 0.5
assert abs(rr_estimate(p * 0.3 + (1 - p) / 2, p) - 0.3) < 1e-12, "Solve yes_share = p · true + (1 − p) / 2 for the true share"
r2 = np.random.default_rng(1)
n = 200000
truly_yes = r2.random(n) < 0.3
honest = r2.random(n) < p
reports = np.where(honest, truly_yes, r2.random(n) < 0.5)
assert abs(rr_estimate(reports.mean(), p) - truly_yes.mean()) < 0.01
shifted = np.array([private_mean([20, 30, 60, 70], 20, 70, 0.5, rng) for _ in range(20000)])
assert abs(shifted.mean() - 45) < 1.0 and abs(shifted.std() - 25 * np.sqrt(2)) < 0.05 * 25 * np.sqrt(2), "For the range 20 to 70 and ε = 0.5, the scale is (70 - 20) / (4 × 0.5) = 25"
--- hint
`np.clip(values, lo, hi)` bounds every value. With n values the sensitivity of the mean is (hi − lo) / n, and the Laplace scale is the sensitivity divided by ε.
:::

:::quiz
Q: A dataset has names removed but keeps ZIP code, date of birth and sex. Is it anonymous?
+ No: those attributes together identify most people
- Yes: without names nobody can be identified, however many other columns are kept
- Only if the dataset is small
- Yes, if it's stored encrypted
E: Linkage attacks join quasi-identifiers like these with public records.

Q: A count is released with the Laplace mechanism at ε = 0.5. What is the noise scale?
= 2
E: The sensitivity of a count is 1, so the scale is 1 / 0.5 = 2.

Q: You answer 10 queries about the same people at ε = 0.3 each. Under basic composition, what's the total privacy cost?
= 3
E: Budgets add: 10 × 0.3 = 3.

Q: Why must values be clipped to a range before computing a differentially private mean?
+ It limits how much one person can change it
- Clipping removes the need for noise, as values are bounded
- Clipping makes the mean exact
- Means can't be computed on data that has no upper bound
E: That limit sets how much noise is needed. Without a bound the sensitivity is unlimited, and no finite noise would give a guarantee.

Q: Federated learning keeps raw data on users' devices. Is that private on its own?
+ No: the model updates can leak information
- Yes: the raw data never leaves the user's device
- Yes, as long as there are more than 1,000 devices
- No, because the raw data is uploaded at a later stage
E: Updates are computed from the data and can reveal it. That's why it's combined with secure aggregation and differential privacy.
:::
