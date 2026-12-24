---
id: dpo
title: Direct Preference Optimisation and Its Relatives
summary: Preference tuning without a reward model or RL loop. The derivation of DPO from the KL-regularised objective, implicit rewards, its failure modes, and variants such as IPO, KTO, ORPO and SimPO.
minutes: 22
xp: 120
tags: dpo, preference optimisation, alignment, post-training
---

RLHF works, but it means training a reward model, sampling from the policy inside the training loop, and juggling four models with PPO's many hyperparameters. **Direct preference optimisation** (DPO; Rafailov et al., 2023) showed that for the same objective you can skip both the reward model and the RL loop, and train on preference pairs with a simple classification-style loss. It quickly became one of the most widely used preference-tuning methods, especially for open models.

## The key derivation

Start from the RLHF objective: maximise reward minus $\beta$ times the KL divergence to a reference policy. Its optimal solution has a closed form:

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\,\exp\!\Big(\frac{r(x, y)}{\beta}\Big),$$

where $Z(x)$ normalises over all possible responses, an intractable sum. Rearranging gives the reward in terms of the policy:

$$r(x, y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x).$$

Substitute this into the Bradley–Terry preference model. The reward only ever appears as a **difference** between two responses to the same prompt, so the troublesome $\beta \log Z(x)$ **cancels**. The result is a loss on the policy directly:

$$\begin{aligned} \mathcal L_{\text{DPO}} &= -\log\sigma\big(\hat r(x, y_w) - \hat r(x, y_l)\big) \\[0.8em] \hat r(x, y) &= \beta\log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \end{aligned}$$

Here $y_w$ is the preferred response and $y_l$ the rejected one. Each $\log\pi(y \mid x)$ is the sum of the log-probabilities of the response's tokens. The quantity $\hat r(x, y)$ acts as an **implicit reward**: the language model is secretly its own reward model.

## Why it caught on

- Two models in memory (the policy and a frozen reference) instead of four.
- No sampling during training: it's **offline**, working from a fixed dataset of pairs.
- Few hyperparameters: mainly $\beta$ (often around 0.1), which sets how strongly the policy is tied to the reference.
- Stable, supervised-style training that standard fine-tuning code can run.

## Failure modes

- **Off-policy data**: the preference pairs usually come from other models, not the policy being trained. Iterative or **online DPO**, which regenerates pairs from the current policy and relabels them, often closes much of the gap with RL.
- **Both likelihoods can fall**: DPO only cares about the *margin*, so it can lower the probability of the chosen response too, as long as the rejected one drops faster. This can hurt quality and output formatting.
- **Over-fitting deterministic preferences**: when one response always wins, the loss pushes the margin towards infinity, weakening the effective KL constraint.
- **Length exploitation**: chosen responses are often longer, and DPO happily learns verbosity.

The lab trains a policy on preference pairs for a single prompt with ten possible responses, so you can watch these effects happen. With plenty of noisy labels, DPO lands close to $\pi^*$, the policy RLHF aims for. With labels that always agree, or only a few pairs, the margins keep growing, the chosen responses lose probability along with the rejected ones, and $\beta$ no longer holds the policy back. IPO, from the table below, stops at its target margin instead.

:::widget dpo
:::

## The variant zoo

| Method | Idea |
|---|---|
| **IPO** | Replaces the log-sigmoid with a squared loss towards a target margin, so the margin can't run off to infinity |
| **KTO** | Uses unpaired thumbs-up or thumbs-down labels, which are much easier to collect than pairs |
| **ORPO** | Folds preference learning into SFT with an odds-ratio term; no reference model |
| **SimPO** | Uses the length-normalised average log-probability as the reward; no reference model |

Which works best depends on data and model, and careful comparisons often find well-tuned DPO competitive. Frontier labs still often use online RL with reward models for their final stages, especially where rewards can be verified automatically.

:::exercise
id: dpo-loss
title: The DPO loss
--- prompt
Write `seq_logprob(token_logps, response_mask)` that sums the per-token log-probabilities over the response tokens only (where the mask is 1). Then write `dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1)`, where each argument is an array of sequence log-probabilities (one per preference pair), returning `(loss, chosen_rewards, rejected_rewards)`: the mean DPO loss, and the implicit rewards $\beta(\log\pi_\theta - \log\pi_{\text{ref}})$ for the chosen and rejected responses. Use `np.logaddexp(0, -x)` for $-\log\sigma(x)$.
--- starter
import numpy as np

def seq_logprob(token_logps, response_mask):
    return float(np.sum(token_logps))

def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    return 0.0, np.zeros(len(pi_chosen)), np.zeros(len(pi_chosen))
--- solution
import numpy as np

def seq_logprob(token_logps, response_mask):
    return float(np.sum(np.asarray(token_logps, dtype=float) * np.asarray(response_mask, dtype=float)))

def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    rc = beta * (np.asarray(pi_chosen, dtype=float) - np.asarray(ref_chosen, dtype=float))
    rr = beta * (np.asarray(pi_rejected, dtype=float) - np.asarray(ref_rejected, dtype=float))
    loss = float(np.mean(np.logaddexp(0, -(rc - rr))))
    return loss, rc, rr
--- tests
import numpy as np
assert seq_logprob([-1.0, -2.0, -0.5, -0.25], [0, 0, 1, 1]) == -0.75, "Sum only the response tokens"
loss, rc, rr = dpo_loss([-10.0], [-12.0], [-10.0], [-12.0])
assert abs(loss - np.log(2)) < 1e-12 and rc[0] == 0 and rr[0] == 0, "When the policy equals the reference, rewards are 0 and the loss is ln 2"
loss2, rc2, rr2 = dpo_loss([-8.0], [-14.0], [-10.0], [-12.0], beta=0.1)
assert np.isclose(rc2[0], 0.2) and np.isclose(rr2[0], -0.2), "Implicit reward = beta × (policy log-prob − reference log-prob)"
assert np.isclose(loss2, np.log1p(np.exp(-0.4))), "Loss = −log sigmoid(chosen reward − rejected reward)"
h = 1e-5
d_chosen = (dpo_loss([-10.0 + h], [-12.0], [-10.0], [-12.0])[0] - dpo_loss([-10.0 - h], [-12.0], [-10.0], [-12.0])[0]) / (2 * h)
d_rejected = (dpo_loss([-10.0], [-12.0 + h], [-10.0], [-12.0])[0] - dpo_loss([-10.0], [-12.0 - h], [-10.0], [-12.0])[0]) / (2 * h)
assert d_chosen < 0 < d_rejected, "Raising the chosen response's probability lowers the loss; raising the rejected one's raises it"
loss3, _, _ = dpo_loss([-20.0], [-30.0], [-10.0], [-12.0])
assert loss3 < np.log(2), "Both log-probs fell, yet the loss improved: DPO only rewards the margin"
batch, _, _ = dpo_loss([0.0, 0.0, 2.0], [0.0] * 3, [0.0] * 3, [0.0] * 3, beta=1.0)
assert abs(batch - 0.504407) < 1e-6, "Average over the batch: (ln 2 + ln 2 + ln(1 + e⁻²)) / 3"
--- hint
Rewards: `rc = beta * (pi_chosen − ref_chosen)` and `rr = beta * (pi_rejected − ref_rejected)`. The loss is the mean of `np.logaddexp(0, −(rc − rr))`.
:::

:::quiz
Q: Why does the intractable normaliser Z(x) disappear from the DPO loss?
+ It's the same for both responses, so it cancels
- Z(x) is always 1, because probabilities add up to 1
- DPO estimates Z(x) with a small number of samples
E: The Bradley–Terry model uses only the difference between two rewards. Both responses share the same prompt x, so the β log Z(x) terms cancel.

Q: How many models does DPO need in memory during training?
= 2
E: The policy being trained and a frozen reference model, versus four for PPO-based RLHF.

Q: A DPO run lowers the log-probabilities of both chosen and rejected responses. Is the loss necessarily getting worse?
+ No: the loss depends only on the gap between the two
- Yes, always, because the model is forgetting how to write the responses it was shown
- Only if β is zero
E: It improves if the rejected response falls faster. This is a known failure mode that can degrade output quality.

Q: Which variant works with unpaired thumbs-up and thumbs-down feedback?
+ KTO
- IPO
- PPO
E: KTO doesn't need two responses to the same prompt.
:::
