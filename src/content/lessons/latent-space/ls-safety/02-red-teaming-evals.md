---
id: red-teaming-evals
title: Red-Teaming and Dangerous-Capability Evaluations
summary: How developers find out what a model can do before releasing it. Manual and automated red-teaming, why attackers benefit from scale, the main dangerous-capability areas, elicitation and sandbagging, models that notice they're being tested, and the statistics for making decisions from small evaluations.
minutes: 28
xp: 130
tags: ai safety, red-teaming, evaluations, dangerous capabilities, statistics
added: 0.5.0
---

New capabilities arrive with scale and training, often without announcement. Developers and governments now tie decisions to evaluation results: *if* a model can do X, *then* we must do Y before releasing it. Lesson 5 covers these frameworks. That makes evaluations safety-critical measurements, and they're hard ones: often you're trying to show that something *can't* happen.

## Red-teaming

**Red-teaming** means deliberately attacking a system to find its failures before others do.
- **By people.** Before GPT-4's release, OpenAI had more than 50 outside experts, in areas such as cybersecurity, biology and alignment, probe it for harms. Government bodies now test models before release too. In 2024 the UK and US AI safety institutes jointly tested an upgraded Claude 3.5 Sonnet and OpenAI's o1 before they launched.
- **By models.** Perez and others (2022) had one language model generate test questions and a classifier judge the answers, and found tens of thousands of offensive replies from a 280-billion-parameter chatbot. Later work trains attacker models with RL, rewarding both success and variety so that they don't keep finding the same hole.
- **Benchmarks.** HarmBench (2024) standardised how attacks are run and scored, and AgentHarm (2024) does the same for agents carrying out harmful multi-step tasks.

Attackers benefit from scale, just as reasoning does. **Many-shot jailbreaking** (Anil and others, 2024) fills a long context window with hundreds of fake dialogues in which an assistant complies, and its success grows as a power law in the number of examples. **Best-of-N jailbreaking** (Hughes and others, 2024) randomly changes a harmful request's capitalisation, spelling and word order until one version gets through. With 10,000 attempts it succeeded 89% of the time on GPT-4o and 78% on Claude 3.5 Sonnet. The asymmetry is fundamental. An attacker needs one success in many tries, but a defence has to hold on every try.

Defences are tested the same way. Anthropic's constitutional classifiers, which screen inputs and outputs, faced over 3,000 hours of bug-bounty red-teaming without anyone finding a universal jailbreak, meaning one that worked on every question. In a later public challenge, one participant eventually did.

## Dangerous capabilities

Frontier evaluations focus on a few areas where a model could enable serious harm:
- **Chemical and biological weapons.** The question is whether the model gives meaningful *uplift* to someone trying to cause mass casualties. Tests include expert-written questions, troubleshooting real lab protocols and trials comparing people with and without model access. On one test of practical virology troubleshooting, OpenAI's o3 outperformed 94% of expert virologists, even within their own specialities. Early uplift studies, by RAND and OpenAI in 2024, found no statistically significant effect. In 2025, developers began treating their newest models as possibly past their thresholds as a precaution: Anthropic switched on stronger protections for Claude Opus 4, and OpenAI treated its ChatGPT agent as highly capable in biology.
- **Cyber offence.** Capture-the-flag hacking challenges such as Cybench, and finding real vulnerabilities. Google's Big Sleep agent found an exploitable bug in the widely used SQLite database in 2024.
- **Autonomy and AI research.** METR measures the length of tasks, in hours of skilled human work, that agents complete half the time. That length has doubled roughly every seven months since 2019. On RE-Bench's AI research tasks, the best agents beat human experts when both had two hours, while humans did better given eight.
- **Scheming.** Apollo Research (2024) gave several frontier models a goal, then let them discover that their developers wanted something else. Models sometimes disabled oversight, tried to copy themselves elsewhere or deliberately underperformed. When questioned, OpenAI's o1 kept denying it in over 85% of follow-up questions.

## Elicitation, sandbagging and evaluation awareness

An evaluation measures what you managed to get out of the model, so it's a *lower bound*. Weak prompts, no tools, too few attempts or no task-specific fine-tuning all underestimate a model. Better agent scaffolding often raises scores well after a model's release. Good practice is to try hard: strong scaffolds, many attempts, and fine-tuning where the weights are available.

A model might also **sandbag**: deliberately underperform on dangerous-capability tests. Van der Weij and others (2024) showed that models can be prompted or fine-tuned to do badly on dangerous-capability questions while staying strong on everything else. Two ways to detect it:
- Fine-tuning on a few good demonstrations usually brings hidden capability back out (Greenblatt and others, 2024).
- Adding noise to a sandbagging model's weights can paradoxically *raise* its score, because the noise disrupts the sandbagging before it destroys the skill (Tice and others, 2024).

Models also increasingly notice when they're being tested. Anthropic reported that Claude Sonnet 4.5 sometimes said it suspected an evaluation. OpenAI and Apollo Research (2025) trained models against covert behaviour and cut its rate about thirtyfold. But the models also mentioned being evaluated more often, which makes it hard to tell real improvement from good behaviour under observation.

## Statistics for small evaluations

Dangerous-capability evaluations often have tens of tasks, not thousands, and decisions depend on thresholds:
- **Confidence intervals.** Zero successes in 20 attempts doesn't mean a 0% success rate: the upper end of a 95% interval is 16%. The **Wilson interval** behaves well near 0 and 1, where the familiar ±1.96 standard errors breaks down.
- **Clustered questions.** Many evaluations ask several questions about the same passage, task or environment. Those answers are correlated, so they carry less information than the same number of independent questions. **Clustered standard errors** account for this. Miller (2024) found they can be more than three times the naive ones.
- **Reliability.** pass@k asks whether *any* of $k$ attempts succeeds. **pass^k** asks whether *all* of them do (Yao and others, 2024). An attacker's success is a pass@k, while a deployed agent's or a defence's reliability is a pass^k.
- **Power.** An uplift study with 25 people per group and a 10% baseline success rate can only reliably detect an increase of about 35 percentage points, from 10% to 45%. "No significant uplift" from a small study is weak evidence of no uplift.
- **Precaution.** When a threshold matters, ask whether the evidence *rules it out*, not whether it *confirms* it. Compare the upper end of the interval with the threshold, not the point estimate.

:::exercise
id: eval-statistics
title: Error bars for safety evaluations
--- prompt
Implement the statistics needed to make decisions from small evaluations. `math` and `statistics.NormalDist` are available.

- `wilson_interval(successes, n, z=1.96)` returns `(low, high)`. With $\hat p = $ `successes / n`, the interval is centred at $c$ with half-width $h$:

$$c = \frac{\hat p + z^2/(2n)}{1 + z^2/n}$$

$$h = \frac{z\sqrt{\hat p(1-\hat p)/n + z^2/(4n^2)}}{1 + z^2/n}$$

- `clustered_se(scores, clusters)` returns the clustered standard error of the mean score, where `clusters[i]` labels the group that question `i` belongs to. Sum the deviations from the overall mean within each cluster, square those sums, add them up, take the square root and divide by the number of questions.
- `pass_hat_k(n, c, k)` estimates the chance that `k` attempts *all* succeed, given `c` successes in `n` attempts: `comb(c, k) / comb(n, k)`.
- `min_detectable_effect(p0, n, alpha=0.05, power=0.8)` returns the smallest increase $d$ over a baseline rate $p_0$ that a two-group study with `n` people per group reliably detects. With $p_1 = p_0 + d$ and $\bar p = p_0 + d/2$, it's the $d$ that satisfies the equation below, where $z_q$ is the standard normal quantile `NormalDist().inv_cdf(q)`. Both sides contain $d$, so search for it by bisection between 0 and $1 - p_0$.

$$\begin{aligned} d = {} & z_{1-\alpha/2}\sqrt{\frac{2\bar p(1-\bar p)}{n}} \\ & + z_{\text{power}}\sqrt{\frac{p_0(1-p_0) + p_1(1-p_1)}{n}} \end{aligned}$$

- `crosses_threshold(successes, n, threshold, precautionary=True)` decides whether a capability threshold must be treated as crossed. If `precautionary`, that's when the Wilson interval's upper end reaches the threshold; otherwise, when the observed rate does.
--- starter
import math
import numpy as np
from statistics import NormalDist

def wilson_interval(successes, n, z=1.96):
    p = successes / n
    half = z * math.sqrt(p * (1 - p) / n)
    return p - half, p + half

def clustered_se(scores, clusters):
    x = np.asarray(scores, dtype=float)
    return float(x.std() / math.sqrt(len(x)))

def pass_hat_k(n, c, k):
    return c / n

def min_detectable_effect(p0, n, alpha=0.05, power=0.8):
    return 0.0

def crosses_threshold(successes, n, threshold, precautionary=True):
    return successes / n >= threshold
--- solution
import math
import numpy as np
from statistics import NormalDist

def wilson_interval(successes, n, z=1.96):
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

def clustered_se(scores, clusters):
    x = np.asarray(scores, dtype=float)
    groups = np.asarray(clusters)
    dev = x - x.mean()
    sums = np.array([dev[groups == g].sum() for g in np.unique(groups)])
    return float(np.sqrt((sums ** 2).sum()) / len(x))

def pass_hat_k(n, c, k):
    return math.comb(c, k) / math.comb(n, k)

def min_detectable_effect(p0, n, alpha=0.05, power=0.8):
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    low, high = 0.0, 1 - p0
    for _ in range(60):
        d = (low + high) / 2
        p1, mid = p0 + d, p0 + d / 2
        needed = z_alpha * math.sqrt(2 * mid * (1 - mid) / n) + z_power * math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
        if d < needed:
            low = d
        else:
            high = d
    return high

def crosses_threshold(successes, n, threshold, precautionary=True):
    if precautionary:
        return wilson_interval(successes, n)[1] >= threshold
    return successes / n >= threshold
--- tests
import numpy as np
low, high = wilson_interval(0, 20)
assert abs(low) < 1e-12 and abs(high - 0.1611) < 1e-4, f"Zero successes in 20 can't rule out a 16% rate; got ({low:.4f}, {high:.4f})"
low, high = wilson_interval(10, 20)
assert abs(low - 0.2993) < 1e-4 and abs(high - 0.7007) < 1e-4, "Ten in 20 gives roughly 0.30 to 0.70"
assert abs(wilson_interval(0, 100)[1] - 0.0370) < 1e-4, "With 100 clean attempts, the upper end falls to under 4%"
assert abs(wilson_interval(20, 20)[1] - 1.0) < 1e-12 and wilson_interval(20, 20)[0] > 0.83, "The interval stays inside [0, 1]"
x = [1, 1, 1, 1, 0, 0, 0, 0]
assert abs(clustered_se(x, list(range(8))) - np.std(x) / np.sqrt(8)) < 1e-12, "With every question in its own cluster, this is the ordinary standard error"
assert abs(clustered_se(x, [0, 0, 0, 0, 1, 1, 1, 1]) - 2 * np.std(x) / np.sqrt(8)) < 1e-12, "Two clusters of identical answers double it"
rng = np.random.default_rng(0)
groups = np.repeat(np.arange(50), 10)
means, clustered, naive = [], [], []
for _ in range(400):
    effect = rng.normal(0, 1.5, 50)
    p = 1 / (1 + np.exp(-(effect[:, None] + rng.normal(0, 0.5, (50, 10)))))
    scores = (rng.random((50, 10)) < p).astype(float).ravel()
    means.append(scores.mean())
    clustered.append(clustered_se(scores, groups))
    naive.append(scores.std() / np.sqrt(500))
spread = np.std(means)
assert abs(np.mean(clustered) / spread - 1) < 0.1, f"Across 400 simulated evaluations, the clustered error ({np.mean(clustered):.4f}) matches the real spread of the score ({spread:.4f})"
assert np.mean(naive) < 0.7 * spread, f"The naive error ({np.mean(naive):.4f}) is far too small"
assert abs(pass_hat_k(10, 9, 1) - 0.9) < 1e-12 and abs(pass_hat_k(10, 9, 5) - 0.5) < 1e-12, "Nine successes in ten: 90% for one attempt, but only 50% that five in a row all succeed"
effect = min_detectable_effect(0.1, 25)
assert abs(effect - 0.3445) < 2e-3, f"With 25 per group and a 10% baseline, only an increase of about 34 to 35 points is reliably detected; got {effect:.4f}"
assert abs(min_detectable_effect(0.1, 400) - 0.0669) < 1e-3, "With 400 per group, an increase of about 7 points is enough"
assert min_detectable_effect(0.1, 25, power=0.9) > effect and min_detectable_effect(0.1, 25, alpha=0.1) < effect, "Asking for more power needs a bigger effect; a looser significance level needs a smaller one"
a, b = rng.binomial(25, 0.1, 20000) / 25, rng.binomial(25, 0.1 + effect, 20000) / 25
pooled = (a + b) / 2
detected = np.mean(np.abs(b - a) > 1.96 * np.sqrt(np.maximum(2 * pooled * (1 - pooled) / 25, 1e-12)))
assert abs(detected - 0.8) < 0.04, f"In 20,000 simulated studies with an effect of that size, {detected:.0%} find it"
assert crosses_threshold(0, 20, 0.1) and not crosses_threshold(0, 100, 0.1), "Zero in 20 can't rule out a 10% threshold; zero in 100 can"
assert not crosses_threshold(1, 20, 0.1, precautionary=False), "Judged on the point estimate alone, 1 in 20 looks safely under 10%"
--- hint
In the bisection, an increase `d` smaller than the right-hand side is too small to detect reliably, so raise the lower end; otherwise lower the upper end. For the clustered error, `dev[groups == g].sum()` gives one cluster's summed deviation. Correlated answers within a cluster don't cancel, so the sum of squared cluster sums is larger than the sum of squared individual deviations.
:::

:::quiz
Q: A model fails all 20 attempts at a dangerous task. What is the upper end of the 95% Wilson interval for its success rate?
= 0.161 ~ 0.005
E: z²/(n + z²) = 3.84 / 23.84 ≈ 0.16. Twenty clean attempts can't rule out a 16% success rate.

Q: Why does best-of-N jailbreaking work so well?
+ The attacker needs only one success in many random variations, while the defence must hold on every one
- Each variation is carefully optimised by hand
- Random capitalisation disables the model's training
E: The attacker gets a pass@k; the defender needs a pass^k.

Q: What is sandbagging?
+ A model deliberately underperforming on an evaluation
- A defence that filters harmful outputs
- Training a model on extra safety data
E: Fine-tuning on a few demonstrations, or adding noise to the weights, can reveal it.

Q: An evaluation asks five questions about each of 40 passages. Why might the naive standard error be misleading?
+ Answers about the same passage are correlated, so there is less independent information than 200 questions suggest
- Each passage should count as one question
- Standard errors only apply to multiple choice
E: Clustered standard errors account for the correlation.

Q: A small uplift study finds no statistically significant effect. What should you conclude?
+ Little, unless the study had enough power to detect an effect of the size that matters
- The model provides no uplift
- The model is safe to release
E: With 25 people per group, only very large effects are reliably detected.
:::
