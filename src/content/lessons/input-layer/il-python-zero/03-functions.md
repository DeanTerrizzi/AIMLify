---
id: functions
title: "Functions: Reusable Pieces of Code"
summary: Package logic into functions with parameters and return values, use defaults and keyword arguments, and check your work with assert. How ML code stays readable.
minutes: 16
xp: 60
tags: python from zero, functions, testing
added: 0.5.0
---

As programs grow, you'll want to name a piece of logic, reuse it, and test it on its own. That's what **functions** are for. You have already used some (`print`, `round`, `len`); now you'll write your own.

## Defining a function

```python
def square(x):
    return x * x

print(square(4))    # 16
```

- `def` starts the definition, followed by the function's name and its **parameters** in brackets.
- The indented body runs each time the function is **called**.
- `return` hands a value back to whoever called it, and ends the function.

When you call `square(4)`, the parameter `x` takes the value 4 for the duration of that call. The value you pass in is called an **argument**.

## return is not print

This is the most common beginner mix-up. `print` shows a value on screen; `return` gives it back so the rest of the program can use it. A function without a `return` gives back the special value `None`:

```python
def shout(x):
    print(x * 2)      # shows 10 on screen...

result = shout(5)
print(result)         # ...but result is None
```

If you need the answer later, `return` it.

## Defaults and keyword arguments

Parameters can have **default values**, used when the caller leaves them out:

```python
def scale(values, factor=2.0):
    return [v * factor for v in values]

scale([1, 2])               # [2.0, 4.0]
scale([1, 2], factor=10)    # [10, 20]
```

Passing `factor=10` by name is a **keyword argument**. It makes calls self-explaining, which is why ML libraries use them everywhere: `train(model, lr=3e-4, epochs=10, batch_size=64)`.

## Scope: what a function can see

Variables created inside a function are **local**: they exist only while it runs and can't clash with names elsewhere. Pass in what a function needs as parameters and return what it produces. Functions written this way, with no hidden inputs or side effects, are easy to test and reuse.

## Functions calling functions

Big tasks are built from small, named steps. The **standard score** (z-score) of a value says how many standard deviations it is from the mean, and it's how features are standardised before training:

$$z_i = \frac{x_i - \bar{x}}{s}, \qquad s = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^2}.$$

That's three small functions: a mean, a standard deviation that uses the mean, and the standardisation that uses both. You'll write them in the exercise.

## Checking your work with assert

`assert condition, "message"` does nothing if the condition is true and stops the program with your message if it's false. It's the simplest form of testing, and it's exactly how the exercises in this app check your code:

```python
assert square(3) == 9, "3 squared should be 9"
```

When comparing floats, allow a little rounding error: `assert abs(a - b) < 1e-9`.

:::exercise
id: py0-standardise
title: Standardise a list of numbers
--- prompt
Write three functions that build on each other:

- `mean(values)`: the average of a list of numbers.
- `std(values)`: the population standard deviation, $\sqrt{\frac{1}{n}\sum (x_i - \bar{x})^2}$. Call your `mean` inside it.
- `standardise(values)`: a new list of z-scores, $(x_i - \bar{x}) / s$.

Use plain Python (`sum`, `len`, loops, and `** 0.5` for a square root); no libraries needed.
--- starter
def mean(values):
    return 0


def std(values):
    return 1


def standardise(values):
    return values
--- solution
def mean(values):
    return sum(values) / len(values)


def std(values):
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def standardise(values):
    m = mean(values)
    s = std(values)
    return [(v - m) / s for v in values]
--- tests
assert mean([2, 4, 6]) == 4, "The mean of 2, 4, 6 is 4"
assert abs(std([2, 4, 4, 4, 5, 5, 7, 9]) - 2.0) < 1e-12, "This classic example has standard deviation 2"
z = standardise([2, 4, 4, 4, 5, 5, 7, 9])
assert len(z) == 8, "Return one z-score per value"
assert abs(z[0] - (-1.5)) < 1e-12 and abs(z[-1] - 2.0) < 1e-12, "2 is 1.5 standard deviations below the mean of 5; 9 is 2 above"
assert abs(mean(z)) < 1e-12, "Standardised values have mean 0"
assert abs(std(z) - 1) < 1e-12, "Standardised values have standard deviation 1"
--- hint
`mean`: `sum(values) / len(values)`. `std`: compute `m = mean(values)`, add up `(v - m) ** 2` over the values, divide by the count, then take `** 0.5`.
:::

:::quiz
Q: What does a Python function return if it has no return statement?
- 0
- An empty string
+ None
- It causes an error
E: Every function returns something; without a return, that something is None.

Q: def scale(values, factor=2.0) is called as scale([1, 2]). What is factor inside the call?
= 2
E: The caller didn't pass factor, so the default 2.0 is used.

Q: Why prefer return over print inside a function that computes a result?
+ return lets the rest of the program use the value
- print is slower, because it has to write every character to the screen
- return also shows the value on screen
- print can't show numbers
E: print only displays; it doesn't hand the value back to the caller.

Q: What happens when assert 2 + 2 == 5, "maths is broken" runs?
+ The program stops with an AssertionError showing "maths is broken"
- Nothing
- It prints "maths is broken" and carries on
- Python changes 2 + 2 to 5
E: A failing assert raises AssertionError with your message. That's how hidden tests report what went wrong.
:::
