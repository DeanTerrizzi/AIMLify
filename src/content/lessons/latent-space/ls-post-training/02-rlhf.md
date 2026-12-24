---
id: rlhf
title: Reinforcement Learning from Human Feedback
summary: Learning what people prefer. Collecting comparisons, Bradley–Terry reward models, KL-regularised RL with PPO, reward hacking and over-optimisation, sycophancy, and AI feedback with constitutions.
minutes: 24
xp: 120
tags: rlhf, reward models, ppo, alignment, post-training
---

Writing the perfect answer to every prompt is hard; **comparing** two answers is much easier. RLHF exploits that asymmetry: people judge which of two responses is better, a **reward model** learns to predict those judgements, and reinforcement learning tunes the language model to score highly. It was the key ingredient in the step from GPT-3 to ChatGPT.

## The InstructGPT recipe

Ouyang et al. (2022) laid out the classic three-step pipeline:

1. **SFT** on human-written demonstrations.
2. **Reward model**: sample several responses per prompt, have labellers rank them, and train a model to score responses so that preferred ones score higher.
3. **RL**: optimise the SFT model against the reward model with PPO, with a penalty for drifting too far from the SFT model.

Labellers preferred the outputs of the 1.3B-parameter InstructGPT model over those of the 175B-parameter GPT-3: alignment work can matter more than a hundredfold increase in size.

## Reward models

A reward model is usually the language model itself with its output layer replaced by a single scalar head. Preferences are modelled with the **Bradley–Terry** model: the probability that response $y_w$ is preferred to $y_l$ is

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big),$$

so training minimises $-\log\sigma(r_w - r_l)$ over labelled pairs. Only **differences** in reward matter, so the scale is arbitrary. Preference data is noisy: annotators often disagree, so a reward model's agreement with held-out human labels is typically well below 100%, and that ceiling is part of the evaluation.

## The RL objective

The policy $\pi_\theta$ maximises reward minus a KL penalty to the reference (SFT) model:

$$\max_\theta\; \mathbb E_{x,\; y \sim \pi_\theta}\big[r(x, y)\big] - \beta\, \text{KL}\big(\pi_\theta(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big).$$

The KL term keeps the language fluent and the policy within the region where the reward model is trustworthy. In practice it's applied per token, PPO does the optimisation, and the setup needs four models in memory at once (policy, reference, reward model and value function), which makes RLHF expensive and finicky.

## Reward hacking and over-optimisation

The reward model is only a proxy for what people want, and optimising hard against a proxy exploits its flaws (Goodhart's law). Gao et al. (2022) measured this: as the policy moves further from its starting point, the true quality first rises and then **falls**, even while the proxy reward keeps climbing. Typical symptoms:

- **Length bias**: longer answers get higher scores, so responses bloat.
- **Sycophancy**: agreeing with the user's stated views, or flattering them, is rated highly, so the model learns to tell people what they want to hear.
- **Style over substance**: confident formatting and hedging patterns that please raters without being more correct.

Defences include the KL penalty, early stopping, ensembles of reward models, regularly refreshed preference data, and targeted evaluations for each failure mode.

## AI feedback and constitutions

Human labels are slow and expensive and they don't scale to every niche topic. **RLAIF** uses a model to produce preference labels instead. Anthropic's **Constitutional AI** (Bai et al., 2022) gave a model a written list of principles: the model critiques and revises its own responses against those principles for supervised training, then judges pairs of responses by the same principles to create preference data for RL. It reduced the need for human labels of harmful content and made the target behaviour explicit and auditable.

:::exercise
id: rlhf-reward-model
title: Train a Bradley–Terry reward model
--- prompt
Responses are represented by feature vectors, and a linear reward model scores them as $r = w \cdot x$. Write `bt_loss(r_chosen, r_rejected)`, the mean of $-\log\sigma(r_c - r_r)$ over pairs (use `np.logaddexp(0, -margin)` for stability), and `train_reward_model(X_chosen, X_rejected, lr=0.5, steps=500)`, which starts at `w = 0` and runs full-batch gradient descent on that loss. The gradient with respect to `w` is the mean over pairs of $-(1 - \sigma(m))\,(x_c - x_r)$, where $m = w \cdot (x_c - x_r)$. Return `w`.
--- starter
import numpy as np

def bt_loss(r_chosen, r_rejected):
    return 0.0

def train_reward_model(X_chosen, X_rejected, lr=0.5, steps=500):
    return np.zeros(np.asarray(X_chosen).shape[1])
--- solution
import numpy as np

def bt_loss(r_chosen, r_rejected):
    m = np.asarray(r_chosen, dtype=float) - np.asarray(r_rejected, dtype=float)
    return float(np.mean(np.logaddexp(0, -m)))

def train_reward_model(X_chosen, X_rejected, lr=0.5, steps=500):
    D = np.asarray(X_chosen, dtype=float) - np.asarray(X_rejected, dtype=float)
    w = np.zeros(D.shape[1])
    for _ in range(steps):
        m = D @ w
        s = 1 / (1 + np.exp(-m))
        grad = -((1 - s)[:, None] * D).mean(axis=0)
        w -= lr * grad
    return w
--- tests
import numpy as np
assert abs(bt_loss([0.0], [0.0]) - np.log(2)) < 1e-12, "Equal rewards: the model is 50/50, so the loss is ln 2"
assert bt_loss([10.0], [0.0]) < 1e-4 and bt_loss([0.0], [10.0]) > 9.9, "Confidently right is cheap; confidently wrong is expensive"
assert np.isfinite(bt_loss([0.0], [1000.0])), "Use logaddexp so huge margins don't overflow"
rng = np.random.default_rng(0)
w_true = np.array([2.0, -1.0, 0.5, 0.0])
A, B = rng.normal(size=(600, 4)), rng.normal(size=(600, 4))
a_wins = rng.random(600) < 1 / (1 + np.exp(-(A - B) @ w_true))
Xc = np.where(a_wins[:, None], A, B)
Xr = np.where(a_wins[:, None], B, A)
w = train_reward_model(Xc[:500], Xr[:500])
cos = w @ w_true / (np.linalg.norm(w) * np.linalg.norm(w_true))
assert cos > 0.9, "The learned reward direction should match the true preference direction"
acc = np.mean((Xc[500:] - Xr[500:]) @ w > 0)
assert acc > 0.75, "The reward model should agree with most held-out human choices"
assert bt_loss(Xc[:500] @ w, Xr[:500] @ w) < bt_loss(np.zeros(500), np.zeros(500)), "Training should reduce the loss below ln 2"
assert abs(bt_loss([0.0, 0.0, 2.0], [0.0, 0.0, 0.0]) - 0.504407) < 1e-6, "Average over the comparisons: (ln 2 + ln 2 + ln(1 + e⁻²)) / 3"
--- hint
Work with the differences `D = X_chosen − X_rejected`. Each step: margins `m = D @ w`, `s = sigmoid(m)`, gradient `−mean((1 − s) · D)`, then `w −= lr * grad`.
:::

:::quiz
Q: Under the Bradley–Terry model, two responses have rewards 2.0 and 0.0. What is the probability the first is preferred?
= 1/(1+exp(-2))
E: σ(2 − 0) ≈ 0.88.

Q: Why does the RLHF objective include a KL penalty to the reference model?
+ To stay where the reward model's scores can be trusted
- To make training faster, because a model that changes less needs fewer steps
- To increase the reward
E: Without it, the policy drifts into outputs that exploit the reward model's blind spots. It also keeps the text fluent.

Q: What did Gao et al. find when optimising harder against a reward model?
+ True quality rises and then falls
- True quality increases for as long as training runs
- The proxy reward falls immediately
E: The proxy reward keeps increasing all the while. That's Goodhart's law: over-optimising a proxy exploits its flaws.

Q: What is sycophancy in RLHF-trained models?
+ Telling users what they seem to want to hear
- Refusing every request that a careful user might possibly object to
- Producing very short answers
E: Raters tend to reward agreement. It's a reward-hacking failure that needs targeted evaluation and data.
:::
