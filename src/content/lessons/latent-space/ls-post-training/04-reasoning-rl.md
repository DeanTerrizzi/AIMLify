---
id: reasoning-rl
title: Reasoning Models and RL with Verifiable Rewards
summary: How models learned to think before answering. Chain-of-thought, test-time compute, RL with checkable rewards, GRPO, the DeepSeek-R1 recipe, process versus outcome rewards, pass@k and the failure modes.
minutes: 26
xp: 120
tags: reasoning, rlvr, grpo, chain of thought, test-time compute
---

From 2024 onwards, the biggest jumps in maths, coding and science benchmarks came from **reasoning models**: language models trained with reinforcement learning to produce long chains of thought before answering. They introduced a second scaling axis beside pretraining: spending more compute at **inference** time buys better answers.

## Chain of thought and test-time compute

Wei et al. (2022) showed that prompting a model with worked examples that reason step by step (**chain-of-thought** prompting) greatly improves multi-step problem solving; even adding "Let's think step by step" helps (Kojima et al., 2022). Generating intermediate steps gives the model more computation per answer, and lets it build on its own partial results.

Extra inference compute can be spent in several ways:

- **Longer reasoning**: more tokens of thinking per answer.
- **Parallel sampling**: generate many answers and choose by majority vote (self-consistency) or with a verifier.
- **Search**: explore and prune partial solutions, guided by a value or reward model.

Reasoning models trained with RL make the first of these native, learning *when* and *how much* to think.

## RL with verifiable rewards

RLHF needs a learned reward model, which can be hacked. For many tasks the reward can instead be **checked**: a maths answer matches the reference, code passes its unit tests, a proof verifies formally, output follows a required format. **RL with verifiable rewards** (RLVR) samples solutions, checks them automatically and reinforces whatever reasoning led to correct answers. OpenAI's o1 (2024) showed the approach at scale; DeepSeek-R1 (2025) published a detailed recipe.

## GRPO

PPO needs a value network as large as the policy to estimate advantages. **Group relative policy optimisation** (GRPO; Shao et al., 2024) drops it: sample a **group** of responses to each prompt, score them, and use each response's reward relative to its group as its advantage,

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}.$$

Responses better than their siblings are reinforced, worse ones discouraged. A clipped, PPO-style ratio objective and a KL term complete the loss. Prompts where every response gets the same reward (all right or all wrong) produce zero advantage and no learning signal, so training data is chosen to be challenging but solvable.

## The DeepSeek-R1 story

- **R1-Zero** applied GRPO directly to a base model with only correctness and format rewards, and no supervised reasoning data. Over training, responses grew longer and the model spontaneously began re-checking and revising its work, including a moment its authors called an "aha moment". But its outputs were hard to read and mixed languages.
- **R1** added a small "cold-start" SFT set of readable reasoning examples before RL, then further rounds of rejection-sampled SFT and RL, including general helpfulness and safety.
- **Distillation**: fine-tuning much smaller models on R1's reasoning traces produced strong small reasoners, and for small models this beat running RL on them directly.

## Process versus outcome rewards

An **outcome** reward judges only the final answer. A **process** reward model (PRM) scores each step. Lightman et al. (2023) found process supervision trained better verifiers on competition maths. However, step-level labels are expensive, and PRMs can themselves be exploited, so many recent recipes rely mainly on outcome rewards plus verification.

## Measuring with pass@k

With sampling, one attempt doesn't tell the whole story. **pass@k** is the probability that at least one of $k$ samples is correct. The standard unbiased estimator (Chen et al., 2021) draws $n \ge k$ samples, counts $c$ correct ones and computes

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

Comparing pass@1 with pass@k for large $k$ is a useful diagnostic: some studies have found RL mostly raises pass@1 by concentrating probability on solutions the base model could already find with enough samples, and the extent to which RL teaches genuinely new reasoning is an active research question.

## Failure modes

- **Reward hacking**: special-casing the visible unit tests, editing the tests, or exploiting a lenient answer checker.
- **Overthinking**: very long reasoning on easy problems wastes compute and latency; length penalties and adjustable "reasoning effort" settings help.
- **Unfaithful reasoning**: the written chain of thought may not reflect what actually drove the answer, which matters if you rely on reading it for oversight.

:::exercise
id: reasoning-grpo-passk
title: GRPO advantages and pass@k
--- prompt
Write `group_advantages(rewards, eps=1e-6)` for a 2-D array with one row per prompt and one column per sampled response: return $(r - \text{mean}) / (\text{std} + \varepsilon)$ computed within each row (use the population standard deviation, NumPy's default). Then write `pass_at_k(n, c, k)`, the unbiased estimator $1 - \binom{n-c}{k}/\binom{n}{k}$ for `c` correct answers among `n` samples (return 1.0 when `n - c < k`).
--- starter
import numpy as np
from math import comb

def group_advantages(rewards, eps=1e-6):
    return np.asarray(rewards, dtype=float)

def pass_at_k(n, c, k):
    return c / n
--- solution
import numpy as np
from math import comb

def group_advantages(rewards, eps=1e-6):
    r = np.asarray(rewards, dtype=float)
    mean = r.mean(axis=1, keepdims=True)
    std = r.std(axis=1, keepdims=True)
    return (r - mean) / (std + eps)

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
--- tests
import numpy as np
A = group_advantages([[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 1]])
assert np.allclose(A[0], [1, -1, -1, 1], atol=1e-5), "Half right: correct answers get +1, wrong ones −1"
assert np.allclose(A[1], 0), "All responses equal: no learning signal from this prompt"
assert A[2, 3] > 1.5 and np.all(A[2, :3] < 0), "A rare success gets a large positive advantage"
assert np.allclose(A.mean(axis=1), 0, atol=1e-9), "Advantages are centred within each group"
assert pass_at_k(10, 0, 5) == 0.0 and pass_at_k(10, 10, 1) == 1.0, "Check the extremes"
assert abs(pass_at_k(20, 5, 1) - 0.25) < 1e-12, "pass@1 is just the fraction correct"
assert abs(pass_at_k(5, 2, 2) - 0.7) < 1e-12, "With 2 of 5 correct, a random pair contains a correct answer 70% of the time"
assert pass_at_k(5, 3, 3) == 1.0, "With only 2 wrong answers, any 3 samples include a correct one"
--- hint
`r.mean(axis=1, keepdims=True)` and `r.std(axis=1, keepdims=True)` keep the shapes broadcastable. For pass@k, `math.comb(n - c, k) / math.comb(n, k)` is the chance that k samples drawn without replacement are all wrong.
:::

:::quiz
Q: What makes a reward "verifiable"?
+ It can be checked automatically
- A human verifies every sample by hand
- It comes from a reward model that's been tested
E: Examples are a matching maths answer and passing unit tests. Verifiable rewards are harder (though not impossible) to hack than learned reward models.

Q: In GRPO, what replaces PPO's learned value function?
+ The average reward of a group of responses
- A larger reward model, which scores every token of the answer instead of the end
- Nothing: GRPO uses raw rewards
E: The responses answer the same prompt. Each one's advantage is its reward relative to the group's mean, usually divided by the group's spread.

Q: You sample 10 solutions and 2 are correct. What is the unbiased estimate of pass@1?
= 0.2
E: pass@1 = c/n.

Q: What did DeepSeek find about small models and reasoning?
+ Distilling into them beat training them with RL
- Small models can't learn to reason at all, by any method
- RL works better than distillation at every model size
E: Distillation transfers the reasoning behaviour cheaply.
:::
