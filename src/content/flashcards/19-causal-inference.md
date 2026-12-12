---
id: causal-inference
title: Causal Inference & Experiments
description: Potential outcomes, confounding, observational designs and the traps in A/B tests.
icon: GitFork
---

Q: Potential outcomes
A: Each unit has an outcome under treatment, $Y(1)$, and under control, $Y(0)$; the effect is the difference. We only ever see one of them: the fundamental problem of causal inference.

Q: ATE, ATT and CATE
A: The average treatment effect over everyone, over the treated only, and conditional on features $x$. They differ when effects vary and treatment wasn't assigned at random.

Q: Why randomisation works
A: Random assignment makes treatment independent of the potential outcomes, so the difference in group means is an unbiased estimate of the average effect.

Q: Confounder
A: A variable that affects both treatment and outcome, creating a non-causal association between them. Adjusting for it, when it's measured, removes that bias.

Q: Collider bias
A: Conditioning on a variable caused by both treatment and outcome creates a spurious association. Among funded start-ups, for instance, founder experience and market size can look negatively related.

Q: The backdoor criterion
A: A set of variables is enough to adjust for if it blocks every path from treatment to outcome that starts with an arrow into the treatment, and contains no descendants of the treatment.

Q: Propensity score
A: $e(x) = P(T = 1 \mid x)$. With no unmeasured confounding, adjusting for $e(x)$ alone is enough, by matching, stratifying or weighting on it.

Q: Inverse propensity weighting
A: Weight treated units by $1/e(x)$ and controls by $1/(1 - e(x))$, creating a pseudo-population in which treatment doesn't depend on $x$. Extreme weights signal poor overlap.

Q: Overlap (positivity)
A: Every kind of unit must have some chance of both treatment and control. Where it fails, the effect can't be estimated from the data, only extrapolated.

Q: Difference-in-differences
A: (treated after − treated before) − (control after − control before). It removes fixed differences between the groups, assuming their trends would have been parallel without treatment.

Q: Instrumental variable
A: Something that shifts treatment, affects the outcome only through treatment, and is as good as randomly assigned. Its effect on the outcome divided by its effect on treatment estimates the effect for compliers.

Q: Regression discontinuity
A: When treatment switches on at a threshold of some score (a test mark, an age), compare units just above and just below it. Valid near the threshold if units can't precisely control their score.

Q: Synthetic control
A: Build a weighted combination of untreated units that tracks the treated unit before the intervention; the gap afterwards estimates the effect. Suits a single treated region or country.

Q: Minimum detectable effect
A: The smallest true effect an experiment would detect at the chosen power and significance. It shrinks like $1/\sqrt{n}$, so halving it takes four times the sample.

Q: Peeking at an A/B test
A: Checking repeatedly and stopping at the first significant result pushes the false-positive rate far above 5%. Fix the sample size in advance, or use sequential tests designed for monitoring.

Q: Novelty and primacy effects
A: Users react to change itself: novelty inflates early gains and habit depresses them. Run the test long enough, and look at effects by cohort over time.

Q: Interference between units
A: One unit's treatment affects another's outcome, as in marketplaces and social networks, breaking the usual experiment assumptions. Randomise by cluster, region or time instead.

Q: Uplift modelling
A: Predict each user's treatment effect, not their outcome, and target the persuadable ones. Evaluate with uplift (Qini) curves on experimental data.

Q: Subgroup fishing
A: Test enough subgroups and some will look significant by chance. Pre-register a few hypotheses, correct for multiple testing, and confirm on new data.

Q: Placebo tests
A: Run your method where the true effect must be zero, such as a fake launch date or an outcome the treatment can't affect. Finding an "effect" there exposes bias in the design.
