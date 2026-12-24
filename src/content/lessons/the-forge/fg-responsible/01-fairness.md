---
id: fairness
title: Fairness
summary: How models can treat groups of people unfairly, and what to do about it. Where bias comes from, kinds of harm, why ignoring protected attributes fails, group fairness metrics and why they conflict, and mitigation before, during and after training.
minutes: 26
xp: 95
tags: responsible ai, fairness, bias, metrics, ethics
added: 0.5.0
---

Models make or shape decisions about people: who gets a loan, which CVs a recruiter sees, whose voice a speech system understands. A model can be accurate on average and still be systematically worse for some groups. Fairness work means finding those gaps, deciding which ones matter, and closing them.

## Where unfairness comes from

Bias can enter at every stage of a project. Harini Suresh and John Guttag's framework (2021) names the main sources:

- **Historical bias**: the data faithfully records an unfair world. A model trained on past hiring decisions learns to repeat whatever favouritism they contained.
- **Representation bias**: some groups are scarce in the training data, so the model is worse for them. A well-known 2018 audit of commercial face-analysis systems found far higher error rates for darker-skinned women than for lighter-skinned men.
- **Measurement bias**: the label is a proxy that means different things for different groups. A widely used health algorithm predicted future *healthcare costs* as a stand-in for *health needs*; because less was spent on Black patients with the same level of illness, it underestimated their needs.
- **Aggregation bias**: one model for groups where the relationship between features and outcome differs.
- **Evaluation bias**: a benchmark that doesn't look like the people who'll use the system.
- **Deployment bias**: a system used for a purpose or a population it wasn't designed for.

## Kinds of harm

- **Allocation harms**: an opportunity or resource is withheld, such as a loan, a job interview or housing.
- **Quality-of-service harms**: the system simply works worse for some people, such as speech recognition that struggles with some accents.
- **Representational harms**: stereotyping, demeaning or erasing groups, such as image search results or a translation system that turns every doctor into "he".

## Why ignoring the attribute doesn't work

Removing gender or ethnicity from the inputs ("fairness through unawareness") rarely helps, because other features act as **proxies**: postcode, first name, the clubs on a CV, career gaps. Worse, without the attribute you can't even *measure* the gaps. Fairness audits usually need the protected attribute, collected and handled carefully, or a careful estimate of it.

## Group fairness metrics

With a decision $\hat{Y}$, a true outcome $Y$ and a group $A$, the common criteria ask for equality across groups of:

| Criterion | What must be equal | For a loan model |
|---|---|---|
| **Demographic parity** | Selection rate | Are approval rates the same? |
| **Equal opportunity** | True positive rate | Are people who'd repay approved at the same rate? |
| **Equalised odds** | True *and* false positive rates | Also: are people who'd default approved at the same rate? |
| **Predictive parity** | Precision (PPV) | Does approval mean the same chance of repaying? |
| **Calibration within groups** | What each score means | Does a score of 0.7 mean a 70% chance in every group? |

In symbols, demographic parity asks for equal $P(\hat{Y} = 1)$, equal opportunity for equal $P(\hat{Y} = 1 \mid Y = 1)$, predictive parity for equal $P(Y = 1 \mid \hat{Y} = 1)$, and calibration for $P(Y = 1 \mid \text{score} = s) = s$ in every group.

A ratio version of demographic parity is the **four-fifths rule**: a selection rate below 80% of the highest group's rate is treated as evidence of adverse impact. It comes from US employment guidelines issued in 1978. In December 2026 the federal agency that enforces job-discrimination law (the EEOC) voted to withdraw their selection standards, although the law against discriminatory effects still stands. The ratio remains a common first check in audits and fairness tools.

## The criteria conflict

When groups have different **base rates** (the share of actual positives), an imperfect classifier can't satisfy predictive parity and equal error rates at the same time. The reason is Bayes' rule, which ties the rates together. With base rate $p$:

$$\text{FPR} = \frac{p}{1 - p} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}.$$

If two groups have the same PPV and the same TPR but different $p$, their false positive rates *must* differ. This was proved independently by two research groups in 2016–17, around the time of a public argument over a US recidivism risk score: one analysis found very different false positive rates for Black and white defendants, and the tool's makers replied that the scores were equally calibrated. Both were right, about different criteria.

So choosing a fairness criterion is a **value judgement** about which errors do most harm and to whom. It should be made explicitly, with domain experts and the people affected, not left to whichever metric a library computes by default.

:::widget fairness
:::

## Beyond groups

- **Individual fairness**: similar people should be treated similarly. It needs a task-specific way to say who's similar.
- **Counterfactual fairness**: would the decision change if the person's group were different, along with everything that group membership causes? It needs a causal model.
- **Intersectionality**: check combinations such as older women or young men from one region. Small subgroups can hide large gaps, so report confidence intervals.

## Mitigation

- **Before training**: collect more representative data, fix biased labels, reweight or resample groups.
- **During training**: add a fairness constraint or penalty to the objective, or train representations that carry little information about the group.
- **After training**: choose group-specific thresholds. Check the law first: in some settings, using a protected attribute in the decision itself is prohibited, even to reduce disparities.
- **Process**: document the choices in a model card, monitor fairness metrics by slice in production, and give people a way to contest decisions.

:::exercise
id: rai-group-metrics
title: Group metrics and equal-opportunity thresholds
--- prompt
`y` and `pred` are lists of 0s and 1s (true outcomes and decisions), and `groups` is a list of group names. Write:

- `group_rates(y, pred, groups)`: a dict from each group to a dict with `"selection_rate"` (share with pred 1), `"tpr"` (share of actual positives with pred 1), `"fpr"` (share of actual negatives with pred 1) and `"ppv"` (share of pred-1 cases that are actually positive). Use `None` for any rate whose denominator is zero.
- `max_gap(rates, metric)`: the largest value of `metric` across groups minus the smallest, ignoring `None` values.
- `equal_opportunity_thresholds(y, scores, groups, target_tpr)`: for each group, the highest threshold t such that predicting 1 when `score >= t` gives a true positive rate of at least `target_tpr` in that group. Sort the group's positive scores from high to low and take the one at 1-based position ⌈target_tpr · n_pos⌉ (subtract 1e-9 before rounding up).
--- starter
def group_rates(y, pred, groups):
    return {}


def max_gap(rates, metric):
    return 0.0


def equal_opportunity_thresholds(y, scores, groups, target_tpr):
    return {g: 0.5 for g in set(groups)}
--- solution
import math

def _rate(num, den):
    return num / den if den else None


def group_rates(y, pred, groups):
    out = {}
    for g in dict.fromkeys(groups):
        idx = [i for i, gi in enumerate(groups) if gi == g]
        pos = [i for i in idx if y[i] == 1]
        neg = [i for i in idx if y[i] == 0]
        sel = [i for i in idx if pred[i] == 1]
        out[g] = {
            "selection_rate": _rate(len(sel), len(idx)),
            "tpr": _rate(sum(pred[i] for i in pos), len(pos)),
            "fpr": _rate(sum(pred[i] for i in neg), len(neg)),
            "ppv": _rate(sum(y[i] for i in sel), len(sel)),
        }
    return out


def max_gap(rates, metric):
    values = [r[metric] for r in rates.values() if r[metric] is not None]
    return max(values) - min(values) if values else 0.0


def equal_opportunity_thresholds(y, scores, groups, target_tpr):
    out = {}
    for g in dict.fromkeys(groups):
        pos = sorted((s for s, yi, gi in zip(scores, y, groups) if gi == g and yi == 1), reverse=True)
        k = max(1, math.ceil(target_tpr * len(pos) - 1e-9))
        out[g] = pos[k - 1]
    return out
--- tests
y = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
pred = [1, 0, 1, 0, 1, 0, 1, 1, 0, 0]
groups = ["a"] * 5 + ["b"] * 5
r = group_rates(y, pred, groups)
assert set(r) == {"a", "b"}, "Return one entry per group"
assert abs(r["a"]["selection_rate"] - 0.6) < 1e-12 and abs(r["b"]["selection_rate"] - 0.4) < 1e-12
assert abs(r["a"]["tpr"] - 2 / 3) < 1e-12 and r["b"]["tpr"] == 1, "TPR: share of actual positives predicted 1"
assert abs(r["a"]["fpr"] - 0.5) < 1e-12 and r["b"]["fpr"] == 0, "FPR: share of actual negatives predicted 1"
assert abs(r["a"]["ppv"] - 2 / 3) < 1e-12 and r["b"]["ppv"] == 1, "PPV: share of predicted positives that are positive"
assert abs(max_gap(r, "fpr") - 0.5) < 1e-12
c = group_rates([0, 0], [0, 0], ["c", "c"])["c"]
assert c["tpr"] is None and c["ppv"] is None and c["fpr"] == 0, "Use None when there are no positives or nobody is selected"
assert abs(max_gap({"x": {"tpr": 0.9}, "y": {"tpr": None}, "z": {"tpr": 0.6}}, "tpr") - 0.3) < 1e-12, "Ignore None values"
scores = [0.9, 0.4, 0.7, 0.8, 0.2, 0.6, 0.55, 0.3, 0.5, 0.1]
y2 = [1, 1, 1, 0, 0, 1, 1, 1, 0, 0]
th = equal_opportunity_thresholds(y2, scores, groups, 2 / 3)
assert th == {"a": 0.7, "b": 0.55}, f"Got {th}"
pred2 = [1 if s >= th[g] else 0 for s, g in zip(scores, groups)]
r2 = group_rates(y2, pred2, groups)
assert max_gap(r2, "tpr") < 1e-12, "These thresholds should equalise the true positive rates"
assert abs(max_gap(r2, "fpr") - 0.5) < 1e-12, "Equal opportunity says nothing about false positive rates, which still differ"
assert abs(group_rates([0] * 4, [1, 1, 1, 0], ["d"] * 4)["d"]["fpr"] - 0.75) < 1e-12, "Three of the four negatives were predicted 1"
assert equal_opportunity_thresholds(y2, scores, groups, 1 / 3) == {"a": 0.9, "b": 0.6}, "To reach one third of the positives, the threshold is each group's highest positive score"
--- hint
For each group, collect the indices of its members, its actual positives, its actual negatives and its predicted positives, then divide. For the thresholds, `sorted(..., reverse=True)` the group's positive scores and index with `k - 1`.
:::

:::quiz
Q: A hiring model is never shown applicants' gender, yet its recommendations still differ by gender. What's the most likely reason?
+ Other features, such as hobbies, act as proxies for it
- The model secretly stores the gender column, and uses it when making a prediction
- Gender differences can't come from data
- The training run was too short
E: Removing an attribute doesn't remove the information other features carry about it.

Q: Which criterion requires that people who would repay a loan are approved at the same rate in every group?
+ Equal opportunity
- Demographic parity
- Predictive parity
- Calibration within groups
E: Equal opportunity equalises the true positive rate.

Q: Group A's selection rate is 50% and group B's is 35%. What is group B's impact ratio, as used by the four-fifths rule?
= 0.7 ~ 1%
E: 0.35 / 0.50 = 0.70, below 0.8, which the rule treats as evidence of adverse impact.

Q: Two groups have different base rates, and your model's precision is the same for both. Can its false positive and false negative rates also be the same for both?
+ Not unless the model is perfect
- Yes, with a separate threshold for each group
- Yes, by collecting more data
- Only for the larger group
E: Bayes' rule links PPV, TPR, FPR and the base rate, so they can't all match when base rates differ.

Q: A health system ranks patients for extra care by predicted future healthcare spending. Patients from a group with less access to care get lower scores at the same level of illness. What kind of bias is this?
+ Measurement bias: spending isn't need
- Representation bias: too few patients are in the data
- Aggregation bias: one model is used for all groups
- Evaluation bias: the test set differs from the patients
E: The label measures something different from what the system is meant to target.
:::
