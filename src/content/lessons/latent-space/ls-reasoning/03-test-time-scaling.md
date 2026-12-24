---
id: test-time-scaling
title: Scaling Compute at Test Time
summary: How accuracy grows with inference compute, and how to spend it well. Why coverage follows a power law; thinking longer versus sampling more; budget forcing and overthinking; choosing a strategy by difficulty; when a small model thinking longer beats a big one; and pricing inference into scaling laws.
minutes: 28
xp: 130
tags: test-time compute, scaling laws, inference, reasoning, sampling
added: 0.5.0
---

For years, the main route to a better model was more training compute. In September 2024, OpenAI's o1 showed accuracy on competition maths rising steadily with *two* kinds of compute: the RL compute spent training it, and the compute it spent thinking at test time. Both curves were roughly straight lines against the logarithm of compute. Test-time compute had become a second scaling axis.

The last two lessons described the ways to spend it: longer chains of thought, which are *sequential*; more samples with voting or a verifier, which are *parallel*; and search. This lesson asks how much each buys, and how to choose.

## Coverage grows like a power law

Brown and others (2024) sampled models up to 10,000 times per problem and tracked **coverage**: the fraction of problems solved by at least one sample. It rose steadily across four orders of magnitude. On SWE-bench Lite, a benchmark of real GitHub issues, DeepSeek-Coder-V2 solved 15.9% with one attempt and 56% with 250, beating the best single-attempt result at the time, 43%. Coverage often fitted an *exponentiated power law*:

$$\text{coverage}(k) \approx \exp(-a\,k^{-b})$$

Why a power law? On any single problem with success rate $p$, the chance that all $k$ samples fail is $(1-p)^k$, which falls *exponentially*. But problems vary, and many have a tiny $p$. Averaging exponential decays over a spread of difficulties gives a much slower power law. Its exponent depends on how many problems are nearly hopeless: if the density of success rates near zero behaves like $p^{\alpha-1}$, the failure rate falls like $k^{-\alpha}$ (Schaeffer and others, 2025). The exercise confirms this numerically.

Two caveats. Coverage counts a problem as solved if *any* sample is right, so turning coverage into accuracy needs a verifier. Without one, Brown and others found that majority voting and reward models stopped improving after a few hundred samples. And problems a model can never solve keep coverage below 100% forever.

## Thinking longer

Sequential scaling lets the model reason for longer before answering. Reasoning models trained with RL learn to spend more tokens on harder problems, and DeepSeek-R1's responses grew steadily longer during training.

**Budget forcing** (s1; Muennighoff and others, 2025) gives direct control over the length. The authors fine-tuned a 32-billion-parameter model on just 1,000 carefully chosen reasoning examples. To make it think less, they cut its reasoning off and forced an answer. To make it think more, they blocked its end-of-thinking token and appended "Wait", which often made it re-check its work and fix mistakes. Accuracy on competition maths rose with the thinking budget before levelling off.

Longer is not always better. Models can spend thousands of tokens on trivial questions, and Gema and others (2025) built tasks on which accuracy *falls* as reasoning gets longer, as models get distracted by irrelevant details, latch onto spurious patterns or lose track of complicated deductions. Products now expose effort settings, and models are trained to judge how much thinking a question needs.

The two kinds of scaling combine: run several long reasoning chains, then vote or verify. On the ARC-AGI-1 puzzles, OpenAI's o3 scored 75.7% with 6 samples per task and 87.5% with 1,024, using about 172 times the compute.

## Spending compute wisely

Snell and others (2024) compared strategies on maths problems at a fixed inference budget. The best one depended on difficulty. On easier problems, having the model revise its own answer one step after another worked best, because the first attempt was usually close. On harder problems, parallel sampling and search guided by a process reward model did better, because they explore genuinely different approaches. Picking the strategy for each question, which they called *compute-optimal* scaling, matched best-of-n while using about a quarter of the compute. In practice, difficulty has to be estimated first, for example from the model's own uncertainty or from a quick first attempt.

They also asked whether a unit of compute is better spent on a bigger model or on more thinking. Generating one token costs about $2N$ FLOPs for a model with $N$ parameters, so a model a tenth the size can draw ten samples for the price of one. On problems where a small model had a reasonable success rate, the small model with extra test-time compute could beat a model 14 times larger at the same total compute. On the hardest problems, the bigger model won. Extra samples multiply the chance of success roughly in proportion to their number, which is worth little when a small model almost never succeeds.

## Pricing inference into scaling laws

The scaling-laws lesson showed that Chinchilla minimises *training* compute, and noted that popular models are deliberately over-trained. Sardana and others (2024) made this precise. A model's lifetime cost is its training plus all the tokens it will ever generate:

$$C \approx 6ND_{\text{train}} + 2ND_{\text{infer}}$$

Fix the quality you need, a target loss, and minimise this lifetime cost. The more a model will be used, the smaller it should be, and the longer it should be trained to make up for its size. With the Chinchilla fit, a model meant to reach a loss of 2.0 should have about 15 billion parameters if it will never be used. If it will generate 10 trillion tokens, about 6.5 billion parameters trained on about 4 trillion tokens is cheaper overall. At 100 trillion tokens, the best choice is about 3.7 billion parameters on 15 trillion tokens.

Reasoning makes inference matter even more, because a single answer can take tens of thousands of tokens of thinking. That is one reason small, heavily trained models, and techniques to make reasoning shorter, get so much attention. The next lesson covers moving reasoning into smaller models.

:::exercise
id: inference-scaling
title: Coverage laws, budgets and lifetime cost
--- prompt
Work out how test-time compute pays off.

**Coverage.**
- `coverage(p, ks)` takes each problem's single-sample success rate `p` and a list of sample counts `ks`. For each `k`, return the expected fraction of problems solved by at least one of `k` samples, as an array.
- `fit_coverage_law(ks, cov)` fits $\text{coverage} \approx \exp(-a\,k^{-b})$. Taking logs twice gives $\log(-\log \text{coverage}) = \log a - b \log k$, a straight line in $\log k$. Fit it with `np.polyfit` and return `(a, b)`.

**A fixed budget.** Generating one token with an `N`-parameter model costs `2 * N` FLOPs.
- `samples_at_budget(budget, params, tokens)` returns how many whole samples of `tokens` tokens the budget pays for.
- `solve_rates_at_budget(p, params, tokens, budget)` returns, for each problem, the chance that at least one of those samples is right. Assume a perfect verifier.

**Lifetime cost.** Use the Chinchilla fit $L = E + A/N^{\alpha} + B/D^{\beta}$, with the constants in the starter.
- `tokens_for_loss(N, target)` returns the training tokens an `N`-parameter model needs to reach the `target` loss, or `float('inf')` if no amount of data is enough.
- `lifetime_flops(N, D_train, D_infer)` returns $6ND_{\text{train}} + 2ND_{\text{infer}}$.
- `cheapest_model(target, D_infer, Ns)` tries each model size in `Ns`. Of those that can reach the target, return `(N, D_train, cost)` for the one with the lowest lifetime cost.
--- starter
import numpy as np

E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28

def coverage(p, ks):
    return np.zeros(len(ks))

def fit_coverage_law(ks, cov):
    return 1.0, 1.0

def samples_at_budget(budget, params, tokens):
    return 1

def solve_rates_at_budget(p, params, tokens, budget):
    return np.asarray(p, dtype=float)

def tokens_for_loss(N, target):
    return 20 * N

def lifetime_flops(N, D_train, D_infer):
    return 6 * N * D_train

def cheapest_model(target, D_infer, Ns):
    N = Ns[0]
    return N, 20 * N, 120 * N * N
--- solution
import numpy as np

E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28

def coverage(p, ks):
    p = np.asarray(p, dtype=float)[:, None]
    ks = np.asarray(ks, dtype=float)[None, :]
    return (1 - (1 - p) ** ks).mean(axis=0)

def fit_coverage_law(ks, cov):
    slope, intercept = np.polyfit(np.log(ks), np.log(-np.log(cov)), 1)
    return float(np.exp(intercept)), float(-slope)

def samples_at_budget(budget, params, tokens):
    return int(budget // (2 * params * tokens))

def solve_rates_at_budget(p, params, tokens, budget):
    k = samples_at_budget(budget, params, tokens)
    return 1 - (1 - np.asarray(p, dtype=float)) ** k

def tokens_for_loss(N, target):
    gap = target - E - A / N ** ALPHA
    return (B / gap) ** (1 / BETA) if gap > 0 else float('inf')

def lifetime_flops(N, D_train, D_infer):
    return 6 * N * D_train + 2 * N * D_infer

def cheapest_model(target, D_infer, Ns):
    best = None
    for N in Ns:
        D = tokens_for_loss(N, target)
        if D == float('inf'):
            continue
        cost = lifetime_flops(N, D, D_infer)
        if best is None or cost < best[2]:
            best = (float(N), float(D), float(cost))
    return best
--- tests
import numpy as np
cov = coverage([0.5, 0.0, 1.0], [1, 2])
assert np.allclose(cov, [0.5, 1.75 / 3]), "Average 1 - (1 - p)^k over problems: one of three problems never gets solved"
ks = 2 ** np.arange(4, 14)
assert np.allclose(fit_coverage_law(ks, np.exp(-3.0 * ks ** -0.4)), [3.0, 0.4]), "An exact power law should be recovered exactly"
rng = np.random.default_rng(0)
for alpha in (0.3, 0.6):
    a, b = fit_coverage_law(ks, coverage(rng.beta(alpha, 3, 20000), ks))
    assert abs(b - alpha) < 0.06, f"When success rates near zero are spread like p^(alpha - 1), the exponent comes out near alpha = {alpha}; got {b:.3f}"
budget = 10 * 2 * 70e9 * 2000
assert samples_at_budget(budget, 70e9, 2000) == 10 and samples_at_budget(budget, 8e9, 2000) == 87, "The budget buys 10 samples from the 70B model or 87 from the 8B model"
p_small = [0.6, 0.05, 0.001, 0.0]
p_big = [0.9, 0.3, 0.1, 0.02]
small = solve_rates_at_budget(p_small, 8e9, 2000, budget)
big = solve_rates_at_budget(p_big, 70e9, 2000, budget)
assert abs(small[1] - (1 - 0.95 ** 87)) < 1e-12, "Chance that at least one of the 87 samples is right"
assert small[1] > big[1], "On a medium problem, 87 tries of the small model beat 10 of the big one"
assert big[2] > small[2] + 0.5 and small[3] == 0, "On the hardest problems, the bigger model wins: more samples can't fix a near-zero success rate"
L = E + A / 70e9 ** ALPHA + B / 1.4e12 ** BETA
assert abs(tokens_for_loss(70e9, L) / 1.4e12 - 1) < 1e-9, "Invert the fit: Chinchilla's own loss needs its 1.4 trillion tokens"
assert tokens_for_loss(1e9, 1.8) == float('inf'), "A 1B model can't reach a loss of 1.8 with any amount of data"
assert lifetime_flops(1e9, 2e10, 1e11) == 6 * 1e9 * 2e10 + 2 * 1e9 * 1e11, "Training plus inference"
Ns = np.logspace(8, 12, 401)
unused, popular, huge = (cheapest_model(2.0, d, Ns) for d in (0.0, 1e13, 1e14))
assert 1.3e10 < unused[0] < 1.7e10, f"Ignoring inference, about 15B parameters is cheapest; got {unused[0]:.3g}"
assert popular[0] < 0.5 * unused[0] and popular[1] / popular[0] > 400, "With 10 trillion tokens of use, a smaller model trained far longer is cheaper overall"
assert huge[0] < popular[0] and huge[1] > popular[1], "More use pushes towards an even smaller model on even more data"
--- hint
For `coverage`, broadcasting `p[:, None]` against `ks[None, :]` gives a table of per-problem coverages to average down the columns. To invert the Chinchilla fit, solve $B/D^{\beta} = L - E - A/N^{\alpha}$ for $D$; if the right-hand side isn't positive, the target is out of reach.
:::

:::quiz
Q: A problem has a 1% chance of being solved per sample. Roughly what is the chance that at least one of 100 samples solves it?
= 0.634 ~ 0.01
E: 1 − 0.99^100 ≈ 0.634.

Q: Each problem's failure rate falls exponentially in the number of samples. Why does coverage over a whole benchmark follow a slower power law?
+ Problems vary in difficulty, and the hardest ones dominate
- Samples from the same model are always identical, so that later ones don't add anything
- Verifiers get worse as more samples are drawn
E: Averaging exponentials over many nearly hopeless problems decays slowly. The tail of very low success rates controls the exponent.

Q: What does budget forcing do to make a model think longer?
+ Blocks the end-of-thinking token and appends "Wait"
- Raises the sampling temperature
- Draws more samples in parallel
E: The extra prompt often makes the model re-check its work before answering.

Q: A small model has a reasonable success rate on a problem. With the same total compute, when does it tend to beat a model many times larger?
+ When it can draw many more samples and a verifier picks the right one
- Never: bigger models always win at equal compute
- Only on the hardest problems
E: On the hardest problems, where the small model almost never succeeds, the bigger model wins.

Q: Why does accounting for inference favour smaller models trained on more tokens?
+ Fewer parameters make every generated token cheaper
- Smaller models reach a lower loss than larger ones do
- Training tokens are free, and inference tokens are not
E: Each token costs about 2N FLOPs for N parameters. Training a smaller model for longer costs more up front but much less over its lifetime of use.
:::
