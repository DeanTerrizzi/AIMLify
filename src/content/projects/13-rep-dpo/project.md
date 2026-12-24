---
id: rep-dpo
kind: replication
paper: Rafailov and others, 2023
title: Direct Preference Optimisation
tagline: Tune a toy language model on people's preferences two ways, with a reward model and with DPO, and find they're the same thing. Then find where DPO breaks.
icon: ThumbsUp
gradient: from-rose-400 to-violet-500
hours: 3
roles: researcher, ai-engineer, ml-engineer
repo: dpo-replication
added: 0.5.0
---
After pretraining, a language model is tuned to give the answers people prefer. The classic recipe is RLHF, reinforcement learning from human feedback (Christiano and others, 2017; Ouyang and others, 2022), and it has three stages. People compare pairs of responses and pick the better one. A reward model learns to score responses so that the preferred ones score higher. Then reinforcement learning teaches the language model to earn a high score without drifting too far from where it started, with the drift measured by the KL divergence:

$$\max_\pi \; \mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta \,\mathrm{KL}\big(\pi \,\|\, \pi_{\text{ref}}\big)$$

The reinforcement learning stage can be slow and unstable, and it needs several models in memory at once. Rafailov and others (2023) started from the fact that this objective has an exact solution, $\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}$. Read backwards, every policy implies a reward, $\beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, up to a constant for each prompt. Put that reward into the reward model's loss and you can train the language model on the comparisons directly, with no reward model and no reinforcement learning. That's DPO, and the paper's subtitle sums it up: your language model is secretly a reward model.

A real language model can write more different responses than there are atoms in the universe, so you'll work with a toy one where everything can be computed exactly. It has 16 prompts, 8 possible responses to each, and a hidden true reward that simulated labellers follow. You'll:

- solve the reinforcement learning stage twice, by policy gradient and by the formula;
- fit a reward model to comparisons;
- write DPO, and IPO, a variant designed to fix one of DPO's weaknesses;
- test the paper's claims, and the weakness that Azar and others (2024) found.

**Before you run anything**, write your prediction below. If the labellers never make mistakes, always picking the better response, does that help DPO or hurt it?

**Why it matters.** DPO and its relatives are how many open models are tuned after pretraining, and AI-engineering and research interviews ask about them: what DPO optimises, how it relates to RLHF, and what β does. You'll be able to derive it, and to show where it goes wrong.

:::writeup
id: claim
title: The claims, in my own words
words: 40
--- prompt
What is the exact solution to the KL-regularised objective, and how does DPO use it to do without a reward model and reinforcement learning?
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the experiment. If the labellers never make mistakes, always picking the better response, does that help DPO or hurt it? Why?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe `results/dpo.png`. How close did DPO come to the best possible trade-off between reward and drift, and how did that change with more comparisons? What happened to DPO, and to IPO, when the labels were never wrong?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Which claims held? Here DPO matched the reward model and reinforcement learning exactly. What about this toy world makes that exact, and what could make the two differ for a real language model? When would you reach for IPO, or for other ways of holding DPO back?
:::
