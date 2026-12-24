---
id: coding-rounds
title: Coding Rounds
summary: The five kinds of coding interview AI and ML candidates face (algorithms, ML from scratch, data wrangling, debugging and LLM application building), a method for every problem, and how to practise efficiently.
minutes: 18
xp: 55
tags: interviews, coding, algorithms, careers
---

Almost every AI and ML interview loop includes coding, and it's the round where otherwise strong candidates most often stumble. The good news is that it's highly trainable: the problem types repeat, and a consistent method handles most of them.

## The five kinds of coding round

1. **Data structures and algorithms**: classic problems on arrays, strings, hash maps, trees, graphs, heaps and dynamic programming. Still common at big tech companies, including for ML roles.
2. **ML from scratch**: implement an algorithm in plain Python or NumPy in about 45 minutes, such as k-means, logistic regression with gradient descent, k-nearest neighbours, a decision-tree split, attention, a mini-batch training loop, or a metric like AUC. Many of AIMLify's lesson exercises are exactly this kind of problem.
3. **Data manipulation**: pandas or SQL tasks: joins, group-bys, window functions, deduplication, point-in-time correct features.
4. **Debugging**: a broken training script whose loss won't fall, with shape bugs, data leakage, a missing `zero_grad`, or wrong normalisation. The Training Run Doctor drill builds this instinct.
5. **LLM application building**: increasingly common for AI engineers: call a model API, parse structured output, add retrieval or a tool, handle errors, and evaluate the results.

## A method that works for any problem

1. **Clarify**: restate the problem; ask about input sizes, edge cases and what to return. Write one or two small examples.
2. **Plan aloud**: describe a straightforward approach and its complexity before coding. If there's an obviously better approach, say so and explain why.
3. **Code cleanly**: meaningful names, small helper functions, no premature cleverness.
4. **Test**: walk through your example by hand, then edge cases: empty input, one element, duplicates, very large values.
5. **Analyse**: state time and space complexity; discuss what you'd change at larger scale.

Keep talking throughout: silence leaves the interviewer nothing to score.

## Patterns to know

- **Algorithms**: hashing, two pointers, sliding windows, sorting with custom keys, heaps for top-k, binary search, BFS and DFS, topological sort, intervals, dynamic programming on sequences and grids.
- **ML coding**: vectorise with NumPy instead of Python loops; track array shapes; use numerically stable forms (log-sum-exp, a stable sigmoid); seed random generators; handle division by zero in metrics; separate fitting from predicting.

## Practise efficiently

- **Cover patterns, not volume**: 100 to 150 problems spread across the patterns above, solved properly, beats 500 skimmed.
- **Time yourself** and practise speaking while you code, out loud, even alone.
- **Review every miss**: write down the idea you didn't see, and retry the problem a few days later.
- In this app: the Practice Arena's coding and algorithms topics, the Tensor Shape Sprint for shape fluency, and Mock Interviews for timed rehearsal.

:::callout interview A classic follow-up
"Now the data doesn't fit in memory" or "now it's spread over 100 machines" is a favourite twist. Have answers ready: streaming one-pass algorithms, chunking, approximate methods, and how to combine partial results. The exercise below is a classic example.
:::

:::exercise
id: career-running-stats
title: Streaming mean and variance
--- prompt
Implement a one-pass, numerically stable running mean and variance using **Welford's algorithm**. Write a class `RunningStats` with attributes `n` and `mean`, a method `push(x)` that adds one value, and a method `variance()` returning the sample variance (divide by `n − 1`; return 0.0 when `n < 2`). Keep a running sum of squared deviations `m2`: on each push, `d = x − mean`, update `mean += d / n`, then `m2 += d * (x − mean)`. Then write `merge(a, b)` returning a new `RunningStats` for the combined data (the follow-up for distributed data).
--- starter
class RunningStats:
    def __init__(self):
        self.n = 0
        self.s = 0.0
        self.s2 = 0.0

    @property
    def mean(self):
        return self.s / self.n if self.n else 0.0

    def push(self, x):
        self.n += 1
        self.s += x
        self.s2 += x * x

    def variance(self):
        if self.n < 2:
            return 0.0
        return (self.s2 - self.s ** 2 / self.n) / (self.n - 1)

def merge(a, b):
    return a
--- solution
class RunningStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def variance(self):
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

def merge(a, b):
    out = RunningStats()
    out.n = a.n + b.n
    if out.n == 0:
        return out
    delta = b.mean - a.mean
    out.mean = a.mean + delta * b.n / out.n
    out.m2 = a.m2 + b.m2 + delta ** 2 * a.n * b.n / out.n
    return out
--- tests
import numpy as np
rng = np.random.default_rng(0)
data = rng.normal(5.0, 2.0, 1000)
rs = RunningStats()
for x in data:
    rs.push(float(x))
assert rs.n == 1000 and np.isclose(rs.mean, data.mean()) and np.isclose(rs.variance(), data.var(ddof=1)), "Mean and sample variance should match NumPy"
assert RunningStats().variance() == 0.0, "With fewer than two values, return 0"
big = 1e9 + rng.normal(0.0, 1.0, 1000)
rb = RunningStats()
for x in big:
    rb.push(float(x))
assert abs(rb.variance() / big.var(ddof=1) - 1) < 1e-4, "The sum-of-squares formula collapses when values are huge (1e9) but their spread is small; Welford's update stays accurate"
a, b = RunningStats(), RunningStats()
for x in data[:300]:
    a.push(float(x))
for x in data[300:]:
    b.push(float(x))
m = merge(a, b)
assert m.n == 1000 and np.isclose(m.mean, data.mean()) and np.isclose(m.variance(), data.var(ddof=1)), "Merging the stats of two halves should equal the stats of the whole"
assert a.n == 300 and b.n == 700, "merge should return a new object and leave a and b as they were"
few = RunningStats()
few.push(7.0)
assert few.mean == 7.0 and few.variance() == 0.0, "One value has no spread to measure: return 0"
joined = merge(RunningStats(), few)
assert joined.n == 1 and joined.mean == 7.0 and merge(RunningStats(), RunningStats()).n == 0, "Merging with an empty RunningStats must work, even when both are empty"
few.push(9.0)
assert few.mean == 8.0 and few.variance() == 2.0, "For 7 and 9, the mean is 8 and the sample variance (1 + 1) / 1 = 2"
--- hint
In `push`, compute `d = x − mean` **before** updating the mean, and use the **updated** mean in `m2 += d * (x − mean)`. To merge: `delta = b.mean − a.mean`, `mean = a.mean + delta · b.n / n`, and `m2 = a.m2 + b.m2 + delta² · a.n · b.n / n`.
:::

:::quiz
Q: What should you do first when given a coding problem?
+ Clarify the problem, and work a small example
- Start coding immediately to save time, and fix any misunderstandings as they come up
- Ask for the solution
E: Misunderstanding the problem is the costliest mistake of all.

Q: Your NumPy implementation loops over every element in Python. What's the usual interview feedback?
+ Use array operations instead
- Python loops are always preferred, as they're clearer
- Rewrite it in C before you go on
E: That's called vectorising, and it's both faster and clearer. Vectorisation is a core expectation in ML coding rounds.

Q: Why does the formula (Σx² − (Σx)²/n)/(n − 1) fail for values around 10⁹ with a spread of about 1?
+ It subtracts two huge, nearly equal numbers
- Python integers overflow, because each of them is stored in only 64 bits of memory
- The formula is mathematically wrong
E: Floating-point rounding destroys the small difference, which is called catastrophic cancellation. Welford's update works with small deviations instead.

Q: A training script's loss never decreases. Which bugs are worth checking first? (Select all that apply.)
+ Gradients not reset between steps (a missing zero_grad)
+ Labels misaligned with inputs, or a wrong loss function
- The code formatting style
E: The Training Run Doctor drill practises exactly this triage.
:::
