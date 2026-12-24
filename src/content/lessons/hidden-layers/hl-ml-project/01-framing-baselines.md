---
id: framing-baselines
title: Framing the Problem and Beating a Baseline
summary: Most failed ML projects fail before any model is trained. Turn a business goal into a well-posed prediction task, define the label and the moment of prediction, and set the baselines every model must beat.
minutes: 20
xp: 80
tags: ml projects, problem framing, baselines
added: 0.5.0
---

"Can we use machine learning to reduce churn?" is not a machine-learning problem yet. Before anyone opens a notebook, the question has to become something a model can actually answer, and whose answer someone will act on. Getting this step wrong wastes months: a beautiful model of the wrong thing is worthless.

## From goal to prediction task

Work through these questions, in this order:

1. **What decision will the prediction change?** "Send a retention offer to customers likely to cancel" is a decision. "Understand churn" is not. If no action follows, you need analysis, not a model.
2. **Is ML even needed?** If a simple rule ("customers who haven't logged in for 30 days") captures most of the value, start with the rule. ML earns its keep when patterns are too many or too subtle for hand-written rules, and when you have data to learn them from.
3. **What exactly is predicted, for whom, and when?** The *unit* (a customer, a transaction, a session), the *moment of prediction* (every Monday morning? at checkout?), and the *horizon* (cancels within the next 30 days).
4. **What is the label?** Pin down the definition: does a customer who pauses their subscription count as churned? Labels defined loosely produce models that learn the definition's quirks.
5. **What can be known at prediction time?** Only information available *before* the moment of prediction may be used as a feature. Everything else is leakage.
6. **How will success be measured?** An offline metric that tracks the decision (precision among the top 5% contacted, say), and the business metric you'll check online (retained revenue).
7. **What are the constraints?** Latency, cost per prediction, interpretability or regulation, fairness, and how often the model must be retrained.

:::callout example Framing churn properly
*Decision:* each Monday, the retention team can call 500 customers. *Task:* rank active customers by the probability they cancel within 30 days, using data up to Sunday night. *Label:* cancellation (pauses excluded) within 30 days of the Monday. *Metric:* the share of real cancellers among the top 500 (precision@500), and later the revenue saved in an experiment. Every word there removes ambiguity that would otherwise surface months later.
:::

## The problem type follows from the decision

The same goal can be framed in several ways, and the framing changes everything downstream:

- **Classification** (will they cancel?), **regression** (how much will they spend?), **ranking** (whom should we call first?), or **time to event** (when will they cancel? see survival analysis).
- If the team can call exactly 500 people, it's really a *ranking* problem: calibrated probabilities matter less than getting the order right at the top.

## Baselines: the bar every model must clear

Before building anything clever, measure how well simple approaches do:

| Baseline | Example | What it tells you |
|---|---|---|
| **Trivial** | predict the majority class, or the mean | the floor: "99% accuracy" is nothing if 99% of customers don't churn |
| **Heuristic** | "no login for 30 days" | what domain knowledge alone achieves |
| **Simple model** | logistic regression on a few features | how much a basic model adds |
| **Human** | an analyst labelling 200 cases | a ceiling for tasks people do well |

Baselines protect you in three ways. They reveal whether the problem is easy or hard. They expose bugs: a model that barely beats the majority class, or one that beats it suspiciously easily, both deserve a closer look. And they give stakeholders an honest reference point: "our model finds twice as many cancellers as the current rule" is a claim people can act on.

## Iterate with error analysis

Once a first model works, the fastest way to improve it is to **look at its mistakes**. Pull 50–100 errors, read them, and sort them into groups: mislabelled examples, a missing feature, a user segment the model handles badly. Then fix the biggest group. This beats blind hyperparameter tuning almost every time, and it's what experienced practitioners do first.

:::exercise
id: proj-baselines
title: Score the baselines first
--- prompt
Write `baselines(y_train, y_test, task)` that returns a dictionary of baseline scores on the **test** set, computed using only the **training** labels:

- For `task == "classification"`: `"majority_accuracy"`, the test accuracy of always predicting the most common training class.
- For `task == "regression"`: `"median_mae"`, the mean absolute error of always predicting the training **median**, and `"mean_rmse"`, the root mean squared error of always predicting the training **mean**.
--- starter
import numpy as np

def baselines(y_train, y_test, task):
    return {}
--- solution
import numpy as np

def baselines(y_train, y_test, task):
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if task == "classification":
        values, counts = np.unique(y_train, return_counts=True)
        majority = values[np.argmax(counts)]
        return {"majority_accuracy": float(np.mean(y_test == majority))}
    med = np.median(y_train)
    mu = np.mean(y_train)
    return {
        "median_mae": float(np.mean(np.abs(y_test - med))),
        "mean_rmse": float(np.sqrt(np.mean((y_test - mu) ** 2))),
    }
--- tests
import numpy as np
b = baselines(["stay"] * 95 + ["churn"] * 5, ["stay"] * 18 + ["churn"] * 2, "classification")
assert abs(b.get("majority_accuracy", -1) - 0.9) < 1e-12, "Always predicting 'stay' is right on 18 of 20 test cases"
r = baselines([1, 2, 3, 100], [2, 4], "regression")
assert abs(r["median_mae"] - 1.0) < 1e-12, "The training median is 2.5, so the absolute errors are 0.5 and 1.5"
assert abs(r["mean_rmse"] - np.sqrt(((2 - 26.5) ** 2 + (4 - 26.5) ** 2) / 2)) < 1e-9, "The training mean is 26.5, dragged up by the outlier"
r3 = baselines([0, 0, 0], [0, 0, 3], "regression")
assert abs(r3["median_mae"] - 1.0) < 1e-12 and abs(r3["mean_rmse"] - np.sqrt(3)) < 1e-12, "Average the errors over all the test rows"
--- hint
`np.unique(y_train, return_counts=True)` gives each class and how often it appears; `np.argmax` picks the most common. For regression use `np.median` and `np.mean` of the training labels.
:::

:::quiz
Q: What should you pin down first when someone asks for "a model to reduce churn"?
+ The decision the prediction will drive, and when it will be made
- Which neural network architecture to use
- How many GPUs are available
- The learning rate
E: Without a decision and a moment of prediction, you can't define the label, the features or the metric.

Q: 99% of customers don't churn. A model scores 99% accuracy. What do you conclude?
+ Nothing yet: a constant "no" also scores 99%
- It's an excellent model that's ready for production
- It's overfitting
- The data must be leaked, as 99% is impossible
E: Compare every model with the trivial baseline before celebrating.

Q: Which feature is unusable for predicting churn on Monday morning?
+ Whether they contacted support on Tuesday
- Number of logins in the whole of last month
- The plan type they were on when the week began
- Account age in days, counted up to last Sunday
E: It isn't known at prediction time, so using it leaks the future.

Q: The team can only contact 500 customers each week. Which framing fits best?
+ Ranking customers, and checking the top 500
- Regression of revenue, so that every customer gets an exact number
- Clustering customers
- Maximising overall accuracy
E: When capacity is fixed, what matters is how good the top of the list is. Precision among the top 500 measures that.

Q: Your first model works. What usually improves it fastest?
+ Grouping its errors, and fixing the biggest group
- Trying a bigger model, until the errors stop falling
- Tuning the learning rate at random
- Training for more epochs, with a lower learning rate
E: Error analysis shows what is actually wrong: labels, missing features or a badly served segment.
:::
