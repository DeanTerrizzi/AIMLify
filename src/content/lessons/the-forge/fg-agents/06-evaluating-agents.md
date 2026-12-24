---
id: evaluating-agents
title: Evaluating Agents
summary: Measure whether an agent actually works, reliably and affordably. Outcome versus trajectory evaluation, environments and checkers, pass@k versus pass^k, cost and step budgets, error analysis on traces, and statistical care with small samples.
minutes: 22
xp: 85
tags: agents, evaluation, reliability, benchmarks
added: 0.5.0
---

Agents are harder to evaluate than single model calls. They take many steps, interact with environments, can reach the right result by different paths, and behave differently on every run. But without evaluation, every prompt tweak or model upgrade is a gamble.

## Outcomes first

The most important question is whether the task got done, judged by the **final state of the environment**, not by what the agent says:

- A coding agent: do the hidden tests pass?
- A booking agent: is there exactly one correct reservation in the database, and no stray ones?
- A support agent: was the customer's refund issued for the right amount, following policy?

That means building **environments** (a sandboxed repository, a mock database, a simulated user) and **checkers** that inspect the final state. It's real engineering work, and it's worth it. Public benchmarks are built the same way: software-engineering tasks graded by test suites, web tasks graded by the final page state, customer-service tasks with a simulated user and policy rules, computer-use tasks graded by the final screen.

## Then the trajectory

Outcome checks say *whether* it worked; the **trajectory** (the sequence of steps) says *how*. Check for:

- **Policy violations** on the way: an unapproved action, reading data it shouldn't have, even when the outcome was right.
- **Wasted effort**: redundant tool calls, loops, unnecessary steps.
- **Bad tool use**: wrong tools, malformed arguments, ignored errors.

Rule-based checks catch many of these; an LLM judge with a rubric (checked against human ratings) can review the rest.

## Reliability: pass@k versus pass^k

Run each task several times. Two metrics answer different questions:

- **pass@k**: the probability that *at least one* of $k$ attempts succeeds. It suits settings where you can try several times and check, such as generating candidate patches that are verified by tests.
- **pass^k**: the probability that *all* $k$ attempts succeed. It suits agents that face customers: each user gets one attempt, so you need the agent to succeed *every* time.

With $n$ runs of a task and $c$ successes, unbiased estimates are

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \qquad \text{pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}.$$

An agent that succeeds 80% of the time has pass^1 = 0.8 but pass^8 ≈ 0.17: it will fail at least once in most groups of eight users. Consistency is its own target.

## Cost, latency and steps

Report, per task: **cost** (tokens and money), **wall-clock time** and **number of steps**, as well as success. An agent that's 2 points more successful but three times more expensive may be the worse choice. Track the distribution, not just the mean, because a few runaway runs can dominate the bill.

## Error analysis

Numbers tell you *that* something is wrong; reading traces tells you *what*. Regularly read a sample of failed trajectories and label the root cause: misunderstood the task, picked the wrong tool, bad arguments, ignored an error, gave up too early, environment problem. Count the categories and fix the biggest first. Often the fix is a better tool description or error message, not a new model.

## Statistical care

Agent evaluations are usually small (tens to hundreds of tasks) and noisy (every run differs). So:

- Run **several trials per task** and average.
- Report **confidence intervals**, for example by bootstrapping over tasks.
- Compare systems on the **same tasks** (a paired comparison) to cancel out task difficulty.
- Keep a **regression suite**: tasks that once failed and were fixed, run on every change.

:::exercise
id: agents-pass-hat-k
title: pass@k and pass^k across tasks
--- prompt
Write three functions using `math.comb`:

- `pass_at_k(n, c, k)` = 1 − C(n − c, k) / C(n, k): the chance that at least one of k attempts succeeds.
- `pass_hat_k(n, c, k)` = C(c, k) / C(n, k): the chance that all k attempts succeed.
- `summarise(results, k)` takes a dict mapping each task to a list of booleans (one per trial) and returns `(mean pass@k, mean pass^k)` averaged over the tasks.
--- starter
import math

def pass_at_k(n, c, k):
    return c / n


def pass_hat_k(n, c, k):
    return c / n


def summarise(results, k):
    rates = [sum(r) / len(r) for r in results.values()]
    mean = sum(rates) / len(rates)
    return mean, mean
--- solution
import math

def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n, c, k):
    return math.comb(c, k) / math.comb(n, k)


def summarise(results, k):
    at, hat = [], []
    for trials in results.values():
        n, c = len(trials), sum(trials)
        at.append(pass_at_k(n, c, k))
        hat.append(pass_hat_k(n, c, k))
    return sum(at) / len(at), sum(hat) / len(hat)
--- tests
assert abs(pass_hat_k(10, 8, 1) - 0.8) < 1e-12, "With k = 1, pass^k is the plain success rate"
assert abs(pass_hat_k(10, 8, 2) - 28 / 45) < 1e-12, "pass^2 with 8 of 10 successes is C(8,2)/C(10,2)"
assert pass_hat_k(10, 9, 10) == 0, "If any trial failed, all 10 can't succeed"
assert abs(pass_at_k(10, 8, 2) - (1 - 1 / 45)) < 1e-12, "pass@2 with 8 of 10 successes is 1 − C(2,2)/C(10,2)"
results = {
    "refund": [True] * 8 + [False] * 2,
    "rebook": [True] * 5 + [False] * 5,
    "cancel": [True] * 10,
}
at, hat = summarise(results, 3)
exp_at = (pass_at_k(10, 8, 3) + pass_at_k(10, 5, 3) + 1) / 3
exp_hat = (pass_hat_k(10, 8, 3) + pass_hat_k(10, 5, 3) + 1) / 3
assert abs(at - exp_at) < 1e-12 and abs(hat - exp_hat) < 1e-12, "Average each metric over tasks"
assert hat < 0.8 < at, "Consistency (pass^k) is much harder than getting it right once (pass@k)"
--- hint
Both estimators are one line with `math.comb`. Remember that `math.comb(a, b)` is 0 when b > a. In `summarise`, compute each task's n and c, then average the two metrics separately.
:::

:::quiz
Q: A support agent succeeds on 90% of attempts, independently. What is the chance that it handles all of the next 5 customers correctly?
= 0.59 ~ 2%
E: 0.9⁵ ≈ 0.59: pass^5. Customer-facing agents need consistency, not just a good average.

Q: Which is the strongest evidence that a booking agent completed its task?
+ The database contains exactly the right reservation and nothing else
- The agent says "Your booking is confirmed"
- The trajectory looks reasonable to a judge model
- It used the booking tool
E: Check the environment's final state; agents can claim success they didn't achieve.

Q: Two agents score 70% and 74% on 50 tasks, one run each. What should you conclude?
+ Not much, with so few tasks
- The second agent is clearly better
- The first agent is clearly better
- Both are broken, as neither is near 100%
E: With 50 tasks, a gap of 4 points is well within the uncertainty. Run several trials per task, compare on the same tasks and report confidence intervals.

Q: After reading 40 failed traces you find: 18 wrong arguments to the search tool, 9 gave up too early, 7 misunderstood the task, 6 environment errors. What do you fix first?
+ The search tool's description and error messages
- Switch to a bigger model, which would call every one of the tools correctly
- Add more tasks to the evaluation
- The environment errors
E: Fix the biggest category first; it's often a tool-design problem rather than a model problem.
:::
