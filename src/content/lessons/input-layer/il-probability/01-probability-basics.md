---
id: probability-basics
title: Probability Basics and Bayes' Rule
summary: Events, conditional probability, independence and Bayes' rule, and why a 95%-accurate classifier can still be wrong most of the time.
minutes: 18
xp: 60
tags: probability, bayes, conditional probability
---

Machine learning is applied probability. A classifier outputs probabilities, a language model is a probability distribution over the next token, and every evaluation metric is a probability in disguise. Let's build the toolkit.

## Probability in one minute

A probability $P(A)$ is a number between 0 and 1 measuring how likely an event $A$ is. The rules you need:

- **Complement:** $P(\text{not } A) = 1 - P(A)$.
- **Union:** $P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$.
- **Conditional probability:** the probability of $A$ *given that* $B$ happened:

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$

- **Independence:** $A$ and $B$ are independent when knowing one tells you nothing about the other, $P(A \mid B) = P(A)$, or equivalently $P(A \cap B) = P(A)\,P(B)$.

## Bayes' rule

Rearranging the definition of conditional probability gives the most important formula in the course:

$$P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E)}.$$

Read it as: the probability of a hypothesis $H$ after seeing evidence $E$ (the **posterior**) equals how well the hypothesis explains the evidence (the **likelihood**) times how plausible it was beforehand (the **prior**), normalised by how likely the evidence is overall. The denominator usually comes from the **law of total probability**:

$$P(E) = P(E \mid H)\,P(H) + P(E \mid \text{not } H)\,P(\text{not } H).$$

## The base-rate trap

A fraud detector catches 95% of fraud (sensitivity) and correctly clears 95% of legitimate transactions (specificity). Fraud is rare: 1% of transactions. The detector flags a transaction. What's the chance it's really fraud?

$$P(\text{fraud} \mid \text{flag}) = \frac{0.95 \times 0.01}{0.95 \times 0.01 + 0.05 \times 0.99} \approx 0.16.$$

Only about 16%. Because legitimate transactions are 99 times more common, the 5% false-alarm rate on them produces far more flags than the real fraud does. Play with the numbers:

:::widget bayes
{"prevalence": 0.01, "sensitivity": 0.95, "specificity": 0.95}
:::

This is the single most common reasoning error about classifiers. It's why precision collapses on rare classes, why fraud and medical models need careful thresholds, and why interviewers love the question.

:::callout interview Interview insight
When you get a Bayes question, say the structure out loud before computing: "I'll pick a population of 10,000 and count the true positives and the false positives." Counting natural frequencies is faster than plugging into the formula, and harder to get wrong under pressure.
:::

## Expectation and variance

A **random variable** $X$ assigns a number to each outcome. Its **expected value** is the probability-weighted average:

$$\E[X] = \sum_x x\,P(X = x).$$

Expectation is **linear**, $\E[aX + bY] = a\E[X] + b\E[Y]$, and this holds *even when $X$ and $Y$ are dependent*. It's one of the most useful facts in probability puzzles.

The **variance** $\Var(X) = \E\big[(X - \E[X])^2\big]$ measures spread, and the standard deviation is its square root. For independent variables, variances add: $\Var(X + Y) = \Var(X) + \Var(Y)$.

:::exercise
id: prob-bayes-posterior
title: Posterior probability of a positive
--- prompt
Write `posterior(prior, sensitivity, specificity)` that returns $P(\text{condition} \mid \text{positive test})$ using Bayes' rule. Sensitivity is $P(\text{positive} \mid \text{condition})$ and specificity is $P(\text{negative} \mid \text{no condition})$.
--- starter
def posterior(prior, sensitivity, specificity):
    # P(condition | positive)
    return sensitivity
--- solution
def posterior(prior, sensitivity, specificity):
    true_pos = sensitivity * prior
    false_pos = (1 - specificity) * (1 - prior)
    return true_pos / (true_pos + false_pos)
--- tests
assert abs(posterior(0.01, 0.95, 0.95) - 0.161) < 0.001, "The fraud example should give about 0.161"
assert abs(posterior(0.5, 0.9, 0.9) - 0.9) < 1e-12, "With a 50% prior, a symmetric test gives posterior = sensitivity"
assert abs(posterior(0.01, 0.99, 0.99) - 0.5) < 1e-12, "1% prevalence with a 99%/99% test gives exactly 0.5"
assert posterior(0.2, 0.8, 0.7) > 0.2, "A positive test should raise the probability above the prior"
--- hint
Numerator: sensitivity × prior. Denominator: that plus the false-positive rate (1 − specificity) times (1 − prior).
:::

:::quiz
Q: P(A ∩ B) = 0.12 and P(B) = 0.3. What is P(A | B)?
= 0.4
E: P(A | B) = P(A ∩ B) / P(B) = 0.12 / 0.3 = 0.4.

Q: A test for a condition with 2% prevalence has 90% sensitivity and a 10% false-positive rate. What is P(condition | positive)? (fraction or decimal)
= 0.018/(0.018+0.098)
E: True positives: 0.9 × 0.02 = 0.018. False positives: 0.1 × 0.98 = 0.098. The posterior is 0.018/0.116 ≈ 0.155.

Q: You roll two fair dice. What is the expected value of their sum?
= 7
E: By linearity, E[X + Y] = E[X] + E[Y] = 3.5 + 3.5 = 7.

Q: Which statements are always true? (Select all that apply.)
+ E[X + Y] = E[X] + E[Y]
- Var(X + Y) = Var(X) + Var(Y)
+ If A and B are independent, P(A ∩ B) = P(A)P(B)
E: Variances add only when the variables are uncorrelated (for example independent). Linearity of expectation needs no such condition.
:::
