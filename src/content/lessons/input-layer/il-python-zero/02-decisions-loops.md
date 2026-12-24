---
id: decisions-loops
title: Decisions and Loops
summary: Make your program choose with if, elif and else, and repeat work with for and while loops. The patterns behind every training loop.
minutes: 16
xp: 60
tags: python from zero, conditionals, loops
added: 0.5.0
---

Programs become useful when they can **choose** (do this or that, depending on the data) and **repeat** (do the same thing for every example). This lesson covers both.

## Comparisons and booleans

A comparison asks a yes/no question and gives back `True` or `False`:

| Code | Question |
|---|---|
| `a == b` | is a equal to b? |
| `a != b` | is a different from b? |
| `a < b`, `a <= b` | is a less than (or equal to) b? |
| `a > b`, `a >= b` | is a greater than (or equal to) b? |

Combine questions with `and` (both must be true), `or` (at least one) and `not` (flip it): `0.4 < p and p < 0.6`. Python even lets you write that as `0.4 < p < 0.6`.

## Making decisions with if

```python
probability = 0.82

if probability >= 0.5:
    label = "spam"
else:
    label = "not spam"
```

The **indentation** (four spaces) is how Python knows which lines belong to the `if`. There are no curly braces: the indentation *is* the structure. Need more than two branches? Use `elif` ("else if"):

```python
if probability >= 0.9:
    action = "block"
elif probability >= 0.5:
    action = "send to review"
else:
    action = "deliver"
```

Python checks the conditions from top to bottom and runs only the first branch that's true.

## Repeating with for

A `for` loop runs its body once for every item in a collection:

```python
for epoch in range(3):
    print("training epoch", epoch)
```

`range(3)` produces 0, 1, 2: it starts at 0 and stops *before* 3. That "stop before" rule trips everyone up at first. `range(1, 4)` gives 1, 2, 3.

You can loop over a list directly:

```python
scores = [0.91, 0.47, 0.66, 0.12]
for s in scores:
    print(s)
```

## The accumulator pattern

Most loops build up an answer: a total, a count, a maximum. Start with an initial value, then update it on every pass:

```python
total = 0
count = 0
for s in scores:
    total += s          # same as: total = total + s
    if s >= 0.5:
        count += 1
print(total / len(scores), count)
```

This is exactly the shape of a training loop: for each batch, compute the loss and add it to a running total.

## while loops, break and continue

A `while` loop repeats *as long as* a condition is true:

```python
loss = 1.0
steps = 0
while loss > 0.01:
    loss = loss * 0.5    # pretend each step halves the loss
    steps += 1
print(steps)             # 7
```

If the condition never becomes false, the loop never ends, so make sure something inside it moves towards the exit. Inside any loop, `break` leaves the loop immediately and `continue` skips to the next pass.

:::exercise
id: py0-thresholds
title: Labels from probabilities
--- prompt
A model outputs probabilities. Write two functions:

- `label(p, threshold=0.5)` returns `"positive"` if `p` is at least `threshold`, otherwise `"negative"`.
- `count_positive(probs, threshold=0.5)` returns how many probabilities in the list `probs` are labelled positive. Use a `for` loop (you can call `label` inside it).
--- starter
def label(p, threshold=0.5):
    return "negative"


def count_positive(probs, threshold=0.5):
    count = 0
    return count
--- solution
def label(p, threshold=0.5):
    if p >= threshold:
        return "positive"
    return "negative"


def count_positive(probs, threshold=0.5):
    count = 0
    for p in probs:
        if label(p, threshold) == "positive":
            count += 1
    return count
--- tests
assert label(0.8) == "positive", "0.8 is above the default threshold of 0.5"
assert label(0.5) == "positive", "Exactly at the threshold counts as positive (>=)"
assert label(0.49) == "negative", "Below the threshold is negative"
assert label(0.7, threshold=0.9) == "negative", "Respect the threshold argument"
assert count_positive([0.9, 0.1, 0.5, 0.3, 0.75]) == 3, "Three of these are at least 0.5"
assert count_positive([0.9, 0.1, 0.5], threshold=0.95) == 0, "None reach 0.95"
assert count_positive([]) == 0, "An empty list has no positives"
--- hint
In `label`, use `if p >= threshold:`. In `count_positive`, loop with `for p in probs:` and add 1 to `count` whenever the label is positive.
:::

:::quiz
Q: Which numbers does range(3) produce?
+ 0, 1, 2
- 1, 2, 3
- 0, 1, 2, 3
- 3
E: range starts at 0 and stops before the end value.

Q: How does Python know which lines belong inside an if or a loop?
+ By their indentation
- By curly braces
- By the word end
- By blank lines
E: Indented lines under the colon form the block. Mixing indentation levels causes an IndentationError.

Q: After this code runs, what is total? total = 0, then for x in [2, 3, 5]: total += x
= 10
E: The loop adds 2, then 3, then 5.

Q: A while loop never stops. What is the most likely cause?
+ Nothing in the loop makes the condition false
- The loop body is indented further than the while line
- Every while loop needs a break, and this one has none
- The condition uses < where Python expects <= instead
E: Each pass must move towards making the condition false, for example by updating the variable it tests.

Q: With p = 0.7, which branch runs? if p >= 0.9: … elif p >= 0.5: … else: …
- The if branch
+ The elif branch
- The else branch
- Both the elif and else branches
E: Python takes the first true condition only. 0.7 fails the first test and passes the second.
:::
