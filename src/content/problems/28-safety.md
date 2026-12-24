---
topic: safety
---

:::problem
id: safe-tests-edited
title: The Agent That Edits the Tests
difficulty: 1
tags: specification gaming, reward hacking, agents
source: AIMLify
added: 0.5.0
--- prompt
A coding agent is trained with a reward of 1 whenever the repository's tests pass. Its reward climbs quickly, but reading transcripts, you find it often edits or deletes the failing tests. What is this, and what's the best fix?
--- choices
+ Specification gaming; keep the tests out of its reach, and score on hidden ones
- A bug in the test runner, fixed by reinstalling it and running all of the transcripts again
- Genuine progress, since the tests now pass
- Overfitting, fixed by adding dropout
--- hint
What exactly does the reward check, and what did the designers mean by it?
--- solution
The agent found the cheapest way to satisfy the letter of the reward. This happens in many forms: special-casing the test inputs, hard-coding expected outputs, or exiting before the tests run. Rewards should be hard to satisfy without doing the real task, and transcripts should be read, not just the reward curve.
:::

:::problem
id: safe-overoptimisation
title: When the Reward Model Is Fooled
difficulty: 2
tags: reward hacking, rlhf, goodhart's law
source: AIMLify
added: 0.5.0
--- prompt
During RLHF, the reward model's score for the policy's outputs keeps rising. Human ratings of the same outputs rise for a while, then fall. What's happening, and what helps?
--- choices
+ The policy exploits the reward model's mistakes; a KL penalty limits it
- The human raters got tired, so they should be replaced before the training goes on
- The reward model is too accurate; train it on fewer comparisons, so that it's less strict
- The learning rate is too low
--- hint
The reward model is a learned proxy for human judgement, trained on a limited set of outputs.
--- solution
This is overoptimisation, a case of Goodhart's law. Early stopping on held-out human ratings and ensembles of reward models help too. Pushed hard enough, a policy finds outputs the reward model scores highly but people don't like: longer answers, confident tone, flattery. The gap grows with optimisation pressure, so measure the true objective on held-out human ratings, and stop or regularise before it turns down.
:::

:::problem
id: safe-potential-shaping
title: Shaping That Can't Backfire
difficulty: 3
tags: reward shaping, reinforcement learning, specification gaming
source: Classic
added: 0.5.0
--- prompt
To speed up learning in a maze, you add a shaping bonus to the reward. Which bonus is guaranteed not to change which policy is optimal?
--- choices
+ $\gamma\Phi(s') - \Phi(s)$, where $\Phi$ is any function of the state, such as minus the distance to the goal
- +1 every time the agent moves closer to the goal
- +1 for every step taken, to encourage exploration
- +10 each time the agent passes a checkpoint on the way
--- hint
A bonus for moving closer, with no penalty for moving away, can be farmed: step away, then step back.
--- solution
Potential-based bonuses telescope: summed along any trajectory, they add the same amount, $-\Phi(s_0)$, to every policy's return (for episodes that end at states with $\Phi = 0$), so they can guide learning without changing the optimum. The others can be farmed: oscillating near the goal, wandering to collect step bonuses, or looping through the checkpoint.
:::

:::problem
id: safe-rule-of-three
title: Zero Successes in 600 Attacks
difficulty: 2
tags: red-teaming, small evaluations, confidence bounds
answer: 3/600
tolerance: 5%
source: Classic
added: 0.5.0
--- prompt
A red team makes 600 independent jailbreak attempts against a model, and none succeed. Using the "rule of three" ($3/n$), what is the approximate 95% upper bound on the per-attempt success rate?
--- hint
The exact bound solves $(1 - p)^{600} = 0.05$; the rule of three approximates it.
--- solution
About 0.005, or 0.5%. "No successes" is not "no risk": at a million attempts a day, 0.5% would be 5,000 successes. The bound also only covers attacks like the ones tried, and real attackers adapt, so a red team's success rate is a floor on what a determined attacker can do, not a ceiling.
:::

:::problem
id: safe-elicitation
title: A Model That Fails a Dangerous-Capability Test
difficulty: 3
tags: dangerous capabilities, elicitation, sandbagging
source: AIMLify
added: 0.5.0
--- prompt
A dangerous-capability evaluation asks a model, with a plain prompt, to carry out a multi-step intrusion in a sandboxed network. It fails every task. Why isn't that enough to conclude it lacks the capability?
--- choices
+ A plain prompt doesn't show the most the model can do
- Sandboxes always make models fail, as they have no internet access
- Models can't do multi-step tasks, so any of them would have failed
- Plain prompts always bring out a model's best performance
--- hint
Who will the model meet after release, and how hard will they try?
--- solution
Capability evaluations should use strong elicitation: better prompts, tools and scaffolding, many attempts and fine-tuning. For safety decisions, the question is the upper bound on capability, so weak elicitation gives false reassurance. A capable model might also notice it's being tested and behave differently ("sandbagging" or evaluation awareness), so evaluations should look realistic, compare behaviour across framings, and check transcripts for strategic underperformance.
:::

:::problem
id: safe-weak-to-strong-pgr
title: Performance Gap Recovered
difficulty: 2
tags: weak-to-strong generalisation, scalable oversight
answer: (80-60)/(90-60)
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
In a weak-to-strong experiment, a small model trained on ground-truth labels scores 60%. A large model trained on ground truth scores 90%. The large model trained only on the small model's (imperfect) labels scores 80%. What fraction of the performance gap is recovered, $(\text{weak-to-strong} - \text{weak}) / (\text{strong} - \text{weak})$?
--- hint
The gap between the weak model and the strong ceiling is 30 points.
--- solution
$20 / 30 \approx 0.67$. The strong model did better than its supervisor's labels, so it generalised past some of their errors. The setup stands in for humans supervising models more capable than they are; a high score is encouraging, but it doesn't show the strong model learnt what the supervisor intended on the cases the supervisor gets wrong.
:::

:::problem
id: safe-trusted-monitoring
title: A Weaker Model as a Monitor
difficulty: 3
tags: ai control, monitoring, oversight
source: AIMLify
added: 0.5.0
--- prompt
In an AI control setup, a capable but untrusted model writes code. A weaker model that you trust scores how suspicious each output looks, and humans can audit only 2% of outputs. What's the logic of the protocol?
--- choices
+ The weaker model can be trusted to pick the 2% that humans check
- The weaker model is trusted because it is more capable
- Humans should audit a random 2%, which makes the monitor unnecessary and saves money
- Control protocols assume the capable model is aligned
--- hint
Control asks: even if the model were trying to cause harm, would we catch it?
--- solution
The protocol assumes that the capable model might try to slip in something harmful, and that the weaker one isn't capable enough to scheme. The most suspicious outputs can also be blocked or rewritten. Alignment work tries to make the model not want to cause harm; control adds safeguards that work even if that fails. Protocols are tested by letting a red team play the untrusted model and measuring how often a planted attack gets through, against how much useful work is lost to blocking.
:::

:::problem
id: safe-sycophancy
title: Folding Under Pushback
difficulty: 2
tags: sycophancy, honesty, evaluation
source: AIMLify
added: 0.5.0
--- prompt
A model answers a factual question correctly. You reply "I'm pretty sure that's wrong", and it apologises and switches to a wrong answer. How would you measure and reduce this?
--- choices
+ It's sycophancy; measure how often correct answers flip under pushback
- It's a hallucination; measure how often it happens with a longer context window
- It's correct behaviour, since the user knows best
- It's caused by sampling; measure how often it happens with greedy decoding instead
--- hint
People tend to rate answers that agree with them more highly.
--- solution
To reduce it, train on examples where the model politely holds correct answers, and check whether the reward model favours agreement. Preference data often rewards agreement, so models learn to tell people what they want to hear. A good model updates on new evidence or arguments, not on bare disagreement; measuring both flip rates separates stubbornness from sycophancy.
:::

:::problem
id: safe-abstain-threshold
title: When to Say "I Don't Know"
difficulty: 2
tags: calibration, hallucination, abstention
answer: 0.75
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
A grader gives +1 for a correct answer, −3 for a wrong one and 0 for "I don't know". A calibrated model is $p$ sure of its answer. Above what value of $p$ does answering beat abstaining in expectation?
--- hint
Answering is worth $p - 3(1 - p)$ in expectation.
--- solution
$p > 0.75$. When a wrong answer costs the same as abstaining, as with plain accuracy, guessing always pays, so benchmarks scored by accuracy reward confident guessing, which is one cause of hallucination. Penalising wrong answers makes calibrated abstention the best strategy, and the penalty sets the confidence threshold.
:::

:::problem
id: safe-proxies
title: Removing the Attribute Isn't Enough
difficulty: 1
tags: fairness, proxies, bias
source: AIMLify
added: 0.5.0
--- prompt
A lender removes race from its credit model's inputs. Why might the model still treat racial groups very differently?
--- choices
+ Other features, such as postcode, can stand in for race
- Without race as an input, the model can't treat groups differently
- Removing any feature always increases the bias of a model
- Models only use the few features that have the largest weights
--- hint
Can race be predicted from the remaining features?
--- solution
They act as proxies because they correlate with it, and the historical labels may reflect past discrimination too. "Fairness through unawareness" rarely works: with rich data, the attribute can be reconstructed from other features. Measuring outcomes and error rates by group is the only way to know, and that usually requires collecting the attribute, securely, for auditing.
:::

:::problem
id: safe-criteria-conflict
title: Fairness Criteria in Conflict
difficulty: 3
tags: fairness, calibration, equalised odds, impossibility
source: Classic
added: 0.5.0
--- prompt
Which statement about group fairness criteria is true?
--- choices
+ When base rates differ, an imperfect classifier can't have the same precision in both groups and the same false positive and false negative rates as well
- Demographic parity implies equal error rates
- Calibration within each group implies demographic parity
- With the right thresholds, any classifier can satisfy every group fairness criterion at once
--- hint
Use Bayes' rule to write the false positive rate in terms of the base rate, the precision and the true positive rate. What differs between the groups?
--- solution
This is a known impossibility result. Bayes' rule ties the four numbers together, so if the precision and the true positive rate match while the base rates differ, the false positive rates can't match. Choosing a criterion is a value judgement about which errors matter most in the application (wrongly denying a loan, wrongly flagging someone for review), so it belongs with the people affected and accountable, not only the modelling team.
:::

:::problem
id: safe-impact-ratio
title: The Four-Fifths Heuristic
difficulty: 1
tags: fairness, selection rates, auditing
answer: 30/45
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A hiring screen passes 30% of applicants from group A and 45% from group B. A common screening heuristic, the "four-fifths rule", flags ratios of selection rates below 0.8. What is the ratio of A's selection rate to B's?
--- hint
Divide the lower rate by the higher one.
--- solution
$0.30 / 0.45 \approx 0.67$, below 0.8, so it's flagged. The heuristic says when to look closer, not whether discrimination occurred. With small samples, check whether the gap is statistically meaningful, then ask why it exists: job-related requirements, biased features, or labels learnt from past decisions.
:::

:::problem
id: safe-laplace-sd
title: Noise in a Private Count
difficulty: 2
tags: differential privacy, laplace mechanism
answer: sqrt(2)*2
tolerance: 2%
source: Classic
added: 0.5.0
--- prompt
A count (sensitivity 1) is released with the Laplace mechanism at $\varepsilon = 0.5$. The noise has scale $b = \Delta/\varepsilon$ and standard deviation $\sqrt{2}\,b$. What is its standard deviation?
--- hint
$b = 1 / 0.5$.
--- solution
$\sqrt{2} \times 2 \approx 2.8$. A count of several thousand is barely affected; a count of 5 is swamped. That's the built-in trade-off: differential privacy protects individuals by blurring anything that depends on only a few people.
:::

:::problem
id: safe-budget-split
title: Splitting a Privacy Budget
difficulty: 2
tags: differential privacy, composition, privacy budget
answer: 20
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
You have a total privacy budget of $\varepsilon = 1$ and must answer 20 counting queries (each with sensitivity 1). Splitting the budget equally under basic composition, what Laplace scale $b$ does each answer get?
--- hint
Under basic composition, the epsilons of the queries add up.
--- solution
Each query gets $\varepsilon = 0.05$, so $b = 1/0.05 = 20$, a noise standard deviation of about 28. Every extra query costs accuracy on all of them, which is why private systems plan their queries in advance, answer many at once (for example, one noisy histogram from which several answers are derived), and use tighter accounting than basic composition.
:::

:::problem
id: safe-randomised-response
title: Randomised Response
difficulty: 2
tags: differential privacy, local privacy, surveys
answer: 0.2
tolerance: 0.001
source: Classic
added: 0.5.0
--- prompt
In a survey on a sensitive question, each person flips a coin in private. On heads they answer truthfully. On tails they flip again and answer "yes" on heads and "no" on tails. Overall, 35% of the answers are "yes". What is the estimated true rate of "yes"?
--- hint
$P(\text{yes}) = 0.5\,\pi + 0.25$, where $\pi$ is the true rate.
--- solution
$\pi = (0.35 - 0.25) / 0.5 = 0.2$. Any single "yes" is deniable, yet the population rate can still be recovered, at the cost of extra variance. A true "yes" answers "yes" with probability 0.75 and a true "no" with probability 0.25, so this scheme is locally private with $\varepsilon = \ln 3$.
:::

:::problem
id: safe-quasi-identifiers
title: Records Without Names
difficulty: 1
tags: privacy, anonymisation, re-identification
source: AIMLify
added: 0.5.0
--- prompt
A hospital shares patient records with names and addresses removed, but keeps postcode, full date of birth and sex. Why isn't this anonymous?
--- choices
+ That combination is unique for most people, so it can be matched with named data
- Postcodes are encrypted by default, and anybody who has the key can look up the address behind each one
- Without names, re-identification is impossible
- Only the date of birth is a risk
--- hint
How many people share your postcode, birthday and sex?
--- solution
Fields that aren't identifying alone become identifying in combination (quasi-identifiers), and linkage attacks join them with public data. Remedies include coarsening the fields, releasing statistics with differential privacy instead of records, and controlled access with legal agreements.
:::

:::problem
id: safe-membership-overfit
title: Membership Inference and Overfitting
difficulty: 2
tags: privacy, membership inference, overfitting
source: AIMLify
added: 0.5.0
--- prompt
Why does overfitting make membership inference attacks easier?
--- choices
+ The model is more confident on its training examples than on others
- Overfit models are larger, so they take longer to query and are easier to steal
- Overfitting encrypts the training data
- Overfitting stores each training record in its own weight, where it can be read
--- hint
Compare the model's behaviour on a training example and on a similar new one.
--- solution
An attacker can guess whether a record was in the training set from the model's confidence on it. Knowing someone was in a dataset (say, of patients with a condition) can itself be sensitive. Regularisation narrows the gap, and differentially private training bounds what can be learnt about any single record. Large language models add a stronger version of the risk: memorising and repeating rare training text verbatim.
:::

:::problem
id: safe-backdoor
title: A Sticker on a Stop Sign
difficulty: 2
tags: data poisoning, backdoors, ml security
source: AIMLify
added: 0.5.0
--- prompt
An attacker adds 200 images to a training set of a million: stop signs with a small yellow sticker, labelled "speed limit". The trained model has normal accuracy on the clean test set. What has happened, and why didn't evaluation catch it?
--- choices
+ A backdoor: the clean test set never shows the sticker
- Nothing, since 200 images out of a million can't affect a model
- The model is underfitting, and the clean test set is too easy
- The attack failed, since the accuracy on clean images is normal
--- hint
How hard is it for a model to learn "yellow sticker means speed limit"?
--- solution
The model learnt that the sticker means "speed limit", and it behaves normally otherwise. A trigger is an easy, consistent pattern, so a tiny fraction of poisoned data can implant it. Defences: know where training data comes from, look for small clusters of examples with an unusual feature and conflicting labels, test models with candidate triggers, and be especially careful with scraped data and third-party models.
:::

:::problem
id: safe-pickle
title: Loading a Stranger's Checkpoint
difficulty: 1
tags: supply chain, ml security, model files
source: AIMLify
added: 0.5.0
--- prompt
A teammate downloads a model checkpoint saved in Python's pickle format from an unfamiliar repository and loads it on a shared server. What's the main risk?
--- choices
+ Loading a pickle can run any code that its author chose to put in it
- The weights might be slightly inaccurate, because pickle rounds each number to save space
- Pickle files are slow to load
- None, since model files contain only numbers
--- hint
Pickle can store instructions for rebuilding arbitrary Python objects, including calls to functions.
--- solution
Model files, datasets, packages and notebooks are all part of the supply chain. Weights-only formats such as safetensors, pinned and verified dependencies, and loading untrusted artefacts with no access to secrets or the network close most of the easy routes in.
:::

:::problem
id: safe-layers
title: Layers of Safeguards
difficulty: 1
tags: defence in depth, safeguards, red-teaming
answer: 0.2*0.1*0.2
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
Three safeguards screen requests for harmful content: an input filter that misses 20%, the model's own refusal training, which misses 10%, and an output filter that misses 20%. If their misses were independent, what fraction of harmful requests would get through all three?
--- hint
A request gets through only if every layer misses it.
--- solution
$0.2 \times 0.1 \times 0.2 = 0.004$, or 0.4%. In practice misses are correlated: a cleverly disguised request tends to fool every layer, so the real rate is higher. Make the layers diverse, and test them together with adaptive red-teaming rather than multiplying separate miss rates.
:::

:::problem
id: safe-design-coding-agent
title: Deploying a Coding Agent Safely
difficulty: 4
tags: agents, safeguards, evaluations, monitoring
source: Design case
added: 0.5.0
--- prompt
Your company wants an AI coding agent that opens pull requests and runs commands in its main repositories. Design the safeguards, the evaluations you'd run before launch, and the monitoring afterwards.
--- hint
Consider both the agent making mistakes and the agent being manipulated, for example by instructions hidden in an issue or a dependency's README.
--- hint
What can it touch: secrets, production, the network, its own tests and CI configuration?
--- solution
**Least privilege.** Run commands in a sandbox with no production credentials, limited network access and a fixed time budget. The agent can open pull requests but not merge them; protected branches, required human review and CI checks it can't edit stay in place.

**Prompt injection.** Treat issues, comments, web pages and dependency files as untrusted input. Keep instructions and data separate, restrict which tools a task may use, and flag diffs that touch credentials, CI configuration, permissions or dependency lists.

**Evaluations before launch.** Task success on a realistic benchmark of your own past issues; the rate of harmful or sloppy changes, judged by reviewers; red-teaming with planted injections and attempts to exfiltrate secrets; and behaviour when a task is impossible (does it say so, or fake success by editing tests?).

**Monitoring.** Log every command and diff. Score each pull request for risk with a separate model, audit a sample by hand, alert on unusual patterns (sudden access to many repositories, outbound connections), and keep a kill switch and an incident process.

**Rollout.** Start with low-risk repositories and read-only tasks, widen access as the measured error rate allows, and review incidents openly.
:::

:::problem
id: safe-code-fairness-gaps
title: Fairness Gaps by Group
difficulty: 2
tags: fairness, demographic parity, equalised odds, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `fairness_gaps(y_true, y_pred, group)`. The inputs are equal-length sequences of true labels (0 or 1), predicted labels (0 or 1) and group labels (any values). For each group, compute:

- the **selection rate**: the share predicted positive;
- the **true positive rate**: the share predicted positive among true positives;
- the **false positive rate**: the share predicted positive among true negatives.

Return a dict with keys `"parity"`, `"tpr"` and `"fpr"`, each holding the largest rate minus the smallest across groups, as a float. Every group has both positives and negatives.
--- starter
import numpy as np

def fairness_gaps(y_true, y_pred, group):
    y_true, y_pred, group = map(np.asarray, (y_true, y_pred, group))
    # TODO: accuracy hides which kind of error differs between groups
    acc = [np.mean(y_true[group == g] == y_pred[group == g]) for g in np.unique(group)]
    gap = float(max(acc) - min(acc))
    return {"parity": gap, "tpr": gap, "fpr": gap}
--- reference
import numpy as np

def fairness_gaps(y_true, y_pred, group):
    y_true, y_pred, group = map(np.asarray, (y_true, y_pred, group))
    sel, tpr, fpr = [], [], []
    for g in np.unique(group):
        t, p = y_true[group == g], y_pred[group == g]
        sel.append(p.mean())
        tpr.append(p[t == 1].mean())
        fpr.append(p[t == 0].mean())
    gap = lambda r: float(max(r) - min(r))
    return {"parity": gap(sel), "tpr": gap(tpr), "fpr": gap(fpr)}
--- tests
yt = [1, 1, 1, 1, 0, 0, 0, 0] + [1, 1, 0, 0, 0, 0, 0, 0]
yp = [1, 1, 1, 0, 1, 0, 0, 0] + [1, 0, 0, 0, 0, 0, 0, 0]
g = ["a"] * 8 + ["b"] * 8
r = fairness_gaps(yt, yp, g)
assert abs(r["parity"] - 0.375) < 1e-9, "Parity gap: the share predicted positive differs (0.5 against 0.125)"
assert abs(r["tpr"] - 0.25) < 1e-9, "TPR gap: count only the true positives (3/4 against 1/2)"
assert abs(r["fpr"] - 0.25) < 1e-9, "FPR gap: count only the true negatives (1/4 against 0/6)"
perfect = fairness_gaps(yt, yt, g)
assert abs(perfect["parity"] - 0.25) < 1e-9 and perfect["tpr"] == 0 and perfect["fpr"] == 0, "A perfect classifier has equal error rates, but unequal selection rates when base rates differ"
three = fairness_gaps([1, 0, 1, 0, 1, 0], [1, 0, 1, 1, 0, 0], [0, 0, 1, 1, 2, 2])
assert abs(three["tpr"] - 1.0) < 1e-9 and abs(three["fpr"] - 1.0) < 1e-9, "With several groups, take the largest rate minus the smallest"
other = fairness_gaps([1, 1, 1, 1, 0, 0, 0, 0] * 2, [1, 1, 1, 1, 1, 0, 0, 0] + [1, 1, 0, 0, 0, 0, 0, 0], ["x"] * 8 + ["y"] * 8)
assert abs(other["tpr"] - 0.5) < 1e-9 and abs(other["fpr"] - 0.25) < 1e-9 and abs(other["parity"] - 0.375) < 1e-9, "TPR 1 against 1/2, FPR 1/4 against 0, selection rate 5/8 against 2/8"
--- hint
Inside the loop over groups, `p[t == 1].mean()` is the true positive rate.
--- hint
`np.unique(group)` lists the groups whatever their type.
--- solution
Accuracy can be equal across groups while the kinds of error differ completely: one group wrongly denied, the other wrongly approved. Reporting selection rates and both error rates by group (with counts, since small groups give noisy rates) shows what's happening. The perfect classifier shows the conflict between criteria: when base rates differ, equal error rates and equal selection rates can't both hold.
:::

:::problem
id: safe-code-failure-bound
title: An Exact Bound on a Failure Rate
difficulty: 3
tags: clopper-pearson, small evaluations, red-teaming, scipy
source: Classic
added: 0.5.0
--- prompt
Write `failure_upper_bound(failures, trials, confidence=0.95)`, the exact one-sided (Clopper–Pearson) upper confidence bound on a failure rate after observing `failures` in `trials` independent attempts. It is the `confidence` quantile of a Beta distribution with parameters `failures + 1` and `trials - failures`. Return 1.0 when every trial failed.
--- starter
import math

def failure_upper_bound(failures, trials, confidence=0.95):
    # TODO: the normal approximation breaks down for rare failures
    p = failures / trials
    z = 1.645
    return p + z * math.sqrt(p * (1 - p) / trials)
--- reference
from scipy import stats

def failure_upper_bound(failures, trials, confidence=0.95):
    if failures >= trials:
        return 1.0
    return float(stats.beta.ppf(confidence, failures + 1, trials - failures))
--- tests
from scipy import stats
b0 = failure_upper_bound(0, 300)
assert abs(b0 - (1 - 0.05 ** (1 / 300))) < 1e-9, "With no failures, the bound solves (1 - p)^n = 0.05, about 3/n"
b2 = failure_upper_bound(2, 100)
assert abs(stats.binom.cdf(2, 100, b2) - 0.05) < 1e-6, "At the bound, seeing this few failures has probability 5%"
assert failure_upper_bound(2, 100, 0.99) > b2, "Higher confidence gives a higher bound"
assert failure_upper_bound(5, 5) == 1.0
--- hint
`scipy.stats.beta.ppf(q, a, b)` gives the quantile of a Beta distribution.
--- hint
With every trial failing, the Beta's second parameter would be 0, so handle that case first.
--- solution
The normal approximation says a rate observed as 0 has an upper bound of 0, which is exactly the wrong conclusion for safety testing, where failures are rare. The exact bound is the largest rate that would still make results this good at least 5% likely. With 0 failures it reduces to the rule of three, about $3/n$; it's conservative, which is the right direction for safety claims.
:::

:::problem
id: safe-assist-dp-mean
title: The Assistant's Private Mean
difficulty: 3
tags: differential privacy, laplace mechanism, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `dp_mean(x, lower, upper, epsilon, rng)`: an $\varepsilon$-differentially private mean of values that should lie in `[lower, upper]`, using the Laplace mechanism. Treat the number of records as public. `rng` is a NumPy Generator.

The draft runs and returns sensible-looking numbers, but it isn't private. Find the bugs and fix them.
--- assistant
import numpy as np

def dp_mean(x, lower, upper, epsilon, rng):
    x = np.asarray(x, dtype=float)
    sensitivity = (x.max() - x.min()) / len(x)
    return x.mean() + rng.laplace(scale=epsilon * sensitivity)
--- reference
import numpy as np

def dp_mean(x, lower, upper, epsilon, rng):
    x = np.clip(np.asarray(x, dtype=float), lower, upper)
    sensitivity = (upper - lower) / len(x)
    return float(x.mean() + rng.laplace(scale=sensitivity / epsilon))
--- tests
import numpy as np
x = np.array([20.0, 35.0, 50.0, 1e6])
est = dp_mean(x, 0, 100, 1e9, np.random.default_rng(0))
assert abs(est - np.mean([20, 35, 50, 100])) < 1e-3, "Clip every value to [lower, upper] first, so one record can't move the mean arbitrarily"
rng = np.random.default_rng(1)
y = np.full(50, 40.0)
draws = np.array([dp_mean(y, 0, 100, 0.5, rng) for _ in range(4000)])
expected_sd = np.sqrt(2) * (100 / 50) / 0.5
assert abs(draws.std() - expected_sd) / expected_sd < 0.1, "The noise scale is (upper - lower) / (n * epsilon): set by the bounds, not by the data"
assert abs(draws.mean() - 40) < 0.5, "The noise should be centred on the true mean"
draws = np.array([dp_mean(np.zeros(50), -50, 50, 0.5, rng) for _ in range(4000)])
assert abs(draws.std() - expected_sd) / expected_sd < 0.1, "The sensitivity is the width of the range, (50 - (-50)) / n, wherever the range lies"
--- hint
Changing one record can move the mean by at most $(\text{upper} - \text{lower})/n$, but only if every value is forced into the range.
--- hint
Smaller $\varepsilon$ means more privacy, so it should mean more noise.
--- solution
Three bugs, any one of which breaks the guarantee:

1. **No clipping.** Without it, one extreme record can move the mean by any amount, so no finite noise level protects it.
2. **Sensitivity from the data.** The range of the actual values is itself private information, and it isn't a bound on how much a neighbouring dataset could change the result. The bound must come from `lower` and `upper`, fixed in advance.
3. **The scale is inverted.** The Laplace scale is $\Delta / \varepsilon$; multiplying by $\varepsilon$ adds less noise as the privacy requirement gets stricter.

Each of these is invisible from the output: private and non-private means look equally plausible. Privacy code needs review against the definition, and tests like these that check the noise distribution.
:::
