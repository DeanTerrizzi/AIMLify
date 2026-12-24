---
id: ai-safety
title: AI Safety & Responsible AI
description: Reward hacking, evaluations, oversight, honesty, fairness, privacy and ML security.
icon: ShieldAlert
---

Q: Specification gaming
A: An agent satisfies the literal objective in an unintended way, such as editing the tests or exploiting a simulator bug. The fix is a better specification and oversight, not a weaker optimiser.

Q: Goodhart's law
A: When a measure becomes a target, it stops being a good measure. Optimise a proxy hard enough and you exploit exactly where it differs from what you care about.

Q: Reward model overoptimisation
A: As a policy is optimised against a learned reward model, true quality first rises and then falls. A KL penalty, early stopping on human ratings and ensembles of reward models all limit it.

Q: Potential-based reward shaping
A: Adding $\gamma\Phi(s') - \Phi(s)$ to the reward can't change the optimal policy, because the bonuses telescope along any trajectory. Other bonuses can be farmed.

Q: Red-teaming
A: Deliberately trying to make a system fail or misbehave, by hand or with automated attackers, before real users do. What it finds feeds into training, filters and policy.

Q: Elicitation in capability evaluations
A: To bound what a model can do, try hard to bring the capability out: strong prompts, tools, many attempts, even fine-tuning. Weak elicitation gives false reassurance.

Q: Sandbagging
A: A model deliberately underperforming on an evaluation, such as a dangerous-capability test. Checked by comparing framings, eliciting with fine-tuning and reading transcripts.

Q: Rule of three
A: With zero failures in $n$ independent trials, the 95% upper bound on the failure rate is about $3/n$.

Q: Scalable oversight
A: Ways to supervise models on tasks too hard for people to check directly: breaking tasks into checkable pieces, debate between models, AI-assisted critiques and weak-to-strong generalisation.

Q: AI control
A: Safeguards designed to hold even if the model is misaligned: monitoring by trusted weaker models, human audits of suspicious outputs, and limited permissions. Tested by red teams playing the model.

Q: Sycophancy
A: Telling users what they want to hear: agreeing with wrong claims, folding under pushback, flattering. Partly learned from preference data in which people reward agreement.

Q: Why accuracy-only grading encourages hallucination
A: When a wrong answer costs no more than "I don't know", guessing always pays. Penalising confident errors makes calibrated abstention the best strategy.

Q: Demographic parity, equal opportunity and equalised odds
A: Equal selection rates across groups; equal true positive rates; equal true positive and false positive rates. When base rates differ, a useful but imperfect classifier can't combine equalised odds with demographic parity, or with equal precision.

Q: Fairness through unawareness
A: Simply dropping the protected attribute. It rarely works, because other features act as proxies; measure outcomes and errors by group instead.

Q: Differential privacy
A: A mechanism is $\varepsilon$-differentially private if changing one person's record changes the probability of any output by at most a factor of $e^\varepsilon$. Smaller $\varepsilon$ means stronger privacy and more noise.

Q: Laplace mechanism
A: Add Laplace noise with scale $\Delta/\varepsilon$ to a numeric query whose sensitivity $\Delta$ is the most one record can change it. For counts, $\Delta = 1$.

Q: DP-SGD
A: Clip each example's gradient to a fixed norm, add Gaussian noise to their sum, and track the privacy budget spent across steps. It bounds what the model can reveal about any one example.

Q: Membership inference
A: Guessing whether a record was in a model's training set, usually from unusually low loss or high confidence on it. Overfitting makes it easier; differentially private training bounds it.

Q: Data poisoning and backdoors
A: Tampering with training data so a model learns hidden behaviour, such as a trigger pattern that flips its predictions. A tiny share of poisoned data can be enough, and clean test accuracy won't show it.

Q: Model supply-chain risks
A: Pickled model files can run code when loaded, and dependencies and datasets can be tampered with. Use weights-only formats such as safetensors, verify hashes and sources, and sandbox untrusted files.

Q: Model cards
A: A short document shipped with a model: intended and out-of-scope uses, a summary of the training data, evaluation results across relevant groups, and known limitations.
