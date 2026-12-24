---
id: classes-errors
title: Classes, Errors and Modules
summary: Bundle data and behaviour into classes (the fit/predict pattern every ML library uses), handle and raise errors properly, and import code from modules.
minutes: 18
xp: 65
tags: python from zero, classes, exceptions, modules
added: 0.5.0
---

Three last ideas complete your Python toolkit: **classes**, which bundle data and the functions that act on it; **exceptions**, which handle things going wrong; and **modules**, which let you use code other people wrote. With these, you can read real machine-learning code.

## Classes: data plus behaviour

A **class** is a blueprint for making objects. Each object carries its own data (**attributes**) and has functions attached (**methods**):

```python
class RunningMean:
    """Keeps the average of numbers seen so far."""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    def add(self, x):
        self.total += x
        self.count += 1

    def value(self):
        return self.total / self.count


loss_tracker = RunningMean()     # make an object from the blueprint
loss_tracker.add(0.9)
loss_tracker.add(0.7)
print(loss_tracker.value())      # 0.8
```

- `__init__` runs automatically when an object is created and sets up its attributes.
- `self` is the object itself. Inside a method, `self.total` means "this object's total". Python passes `self` for you: you call `loss_tracker.add(0.9)`, not `add(loss_tracker, 0.9)`.
- Each object has its own data: two trackers don't share their totals.

## The fit/predict pattern

Almost every ML library is built from classes with the same two methods, popularised by scikit-learn:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()     # create: choose the kind of model and its settings
model.fit(X_train, y_train)      # learn the parameters from data, stored inside the object
predictions = model.predict(X_test)
```

`fit` stores what it learned as attributes (scikit-learn names them with a trailing underscore, like `coef_`), and `predict` uses them. You'll write your own tiny model class in the exercise.

## When things go wrong: exceptions

When Python hits a problem it **raises an exception**. The ones you'll meet most:

| Exception | Typical cause |
|---|---|
| `NameError` | a misspelled or undefined variable |
| `TypeError` | the wrong type, like `"3" + 4` |
| `IndexError` | a list index past the end |
| `KeyError` | a missing dictionary key |
| `ZeroDivisionError` | dividing by zero |
| `ValueError` | the right type but an unacceptable value |

You can **catch** an exception and recover with `try` and `except`:

```python
try:
    ratio = hits / attempts
except ZeroDivisionError:
    ratio = 0.0
```

Catch only the specific errors you expect and can handle. A bare `except:` hides real bugs.

## Raising your own errors

Good functions refuse bad input loudly, with a clear message, rather than returning nonsense:

```python
def mean(values):
    if len(values) == 0:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)
```

A clear error at the right moment saves hours of debugging later: "silent" failures are the worst kind in machine learning, because a model trained on bad data still produces numbers.

## Modules: standing on other people's code

A **module** is a file of Python code you can **import**:

```python
import math
print(math.sqrt(16))                  # 4.0

from collections import Counter
Counter("banana").most_common(1)      # [('a', 3)]

import numpy as np                    # the standard nickname
```

Collections of modules are **packages**. On your own computer you install them with `pip install numpy`; in AIMLify, NumPy is built in, and pandas, scikit-learn and matplotlib are fetched automatically the first time you import them.

You now know enough Python for machine learning. The next module, *Python & NumPy for ML*, moves faster and introduces the libraries that do the heavy lifting.

:::exercise
id: py0-mean-predictor
title: Your first model class
--- prompt
Write a class `MeanPredictor`, the simplest possible model: it predicts the training average for everything. (It's also a genuinely useful **baseline**: a real model must beat it.)

- `fit(self, y)` stores the mean of the list `y` in `self.mean_`, then returns `self`. If `y` is empty, raise a `ValueError`.
- `predict(self, n)` returns a list of `n` copies of the stored mean. If `fit` hasn't been called yet, raise a `RuntimeError`.

Start `self.mean_` as `None` in `__init__`.
--- starter
class MeanPredictor:
    def __init__(self):
        self.mean_ = None

    def fit(self, y):
        return self

    def predict(self, n):
        return []
--- solution
class MeanPredictor:
    def __init__(self):
        self.mean_ = None

    def fit(self, y):
        if len(y) == 0:
            raise ValueError("fit() needs at least one target value")
        self.mean_ = sum(y) / len(y)
        return self

    def predict(self, n):
        if self.mean_ is None:
            raise RuntimeError("call fit() before predict()")
        return [self.mean_] * n
--- tests
m = MeanPredictor().fit([3, 5, 10])
assert m.mean_ == 6, "fit should store the mean of y in mean_"
assert m.predict(2) == [6, 6], "predict(n) returns n copies of the mean"
try:
    MeanPredictor().predict(1)
    raised = False
except RuntimeError:
    raised = True
assert raised, "predict before fit should raise RuntimeError"
try:
    MeanPredictor().fit([])
    raised = False
except ValueError:
    raised = True
assert raised, "fit on an empty list should raise ValueError"
--- hint
In `fit`: check `if len(y) == 0: raise ValueError("...")`, then `self.mean_ = sum(y) / len(y)` and `return self`. In `predict`: `if self.mean_ is None: raise RuntimeError("...")`, then `return [self.mean_] * n`.
:::

:::quiz
Q: Inside a method, what does self refer to?
+ The object the method was called on
- The class's name
- The first argument the caller typed
- The module
E: model.fit(y) runs fit with self = model, so self.mean_ is that model's own attribute.

Q: In scikit-learn, what does model.fit(X, y) do?
+ Learns the model's parameters from the data and stores them in the model object
- Makes predictions for X
- Checks that X and y have the same length, and nothing else
- Saves the model to disk
E: fit learns; predict applies what was learned.

Q: Which exception does d["missing"] raise for a dictionary without that key?
- IndexError
+ KeyError
- ValueError
- NameError
E: Dictionaries raise KeyError for unknown keys. Lists raise IndexError for positions past the end.

Q: Why is a bare except: (catching everything) usually a bad idea?
+ It hides bugs you didn't expect
- It's slower than catching one error at a time
- Python doesn't allow it
- It only catches KeyError, and misses all the others
E: Catch the specific exceptions you expect, so real bugs still surface.
:::
