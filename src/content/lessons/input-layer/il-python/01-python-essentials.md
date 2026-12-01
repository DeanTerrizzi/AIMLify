---
id: python-essentials
title: Python Essentials for ML
summary: The parts of Python that ML code uses every day: comprehensions, dictionaries, functions, generators and classes.
minutes: 18
xp: 60
tags: python, programming
---

Python is the language of machine learning. Not because it's fast (it isn't), but because it's readable and glues together fast libraries written in C, C++ and CUDA. You'll spend your career reading Python as much as writing it, so this lesson focuses on the idioms you'll see everywhere.

## Lists, dictionaries and comprehensions

Comprehensions build collections in one readable line:

```python
labels = ["cat", "dog", "cat", "bird"]
lengths = [len(s) for s in labels]              # [3, 3, 3, 4]
cats = [s for s in labels if s == "cat"]         # ['cat', 'cat']
vocab = {word: i for i, word in enumerate(sorted(set(labels)))}
# {'bird': 0, 'cat': 1, 'dog': 2}: a vocabulary, mapping words to integer ids
```

Dictionaries are hash maps: lookups take constant time on average. ML code uses them constantly for vocabularies, configs and counts. `collections.Counter` is a dictionary built for counting:

```python
from collections import Counter
Counter(labels).most_common(1)   # [('cat', 2)]: the majority class
```

## Functions, defaults and unpacking

```python
def train(model, data, lr=0.01, epochs=10, **kwargs):
    ...

config = {"lr": 3e-4, "epochs": 5}
train(model, data, **config)        # unpack a dict into keyword arguments
```

Avoid mutable default arguments (`def f(x=[])`): the same list is shared between calls. Use `None` and create the list inside.

`zip` walks several sequences in step, which is perfect for predictions and labels:

```python
correct = sum(p == y for p, y in zip(preds, labels))
```

## Generators: data one piece at a time

Datasets often don't fit in memory. A **generator** produces items lazily with `yield`, and that's exactly how data loaders feed mini-batches to a model:

```python
def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]

for batch in batches(list(range(10)), 4):
    print(batch)       # [0, 1, 2, 3], then [4, 5, 6, 7], then [8, 9]
```

## Classes

Models, datasets and layers are usually classes. PyTorch's `nn.Module` and scikit-learn's estimators both follow the pattern "store parameters in `__init__`, do the work in a method":

```python
class MajorityClassifier:
    """A baseline that always predicts the most common training label."""

    def fit(self, X, y):
        self.label_ = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X):
        return [self.label_ for _ in X]
```

That baseline is not a joke. Before training anything fancy, check what the majority class scores. If 95% of transactions are legitimate, a model with 95% accuracy has learned nothing.

:::callout tip Read errors from the bottom up
A Python traceback lists the call chain from the outside in. The last line names the actual error (`KeyError`, `ValueError: shapes (3,) and (4,) not aligned`…), and the lines just above it show where it happened in *your* code.
:::

:::exercise
id: py-accuracy
title: Accuracy in plain Python
--- prompt
Write `accuracy(preds, labels)` that returns the fraction of positions where the prediction equals the label, as a float between 0 and 1. Return `0.0` for empty lists. Don't use NumPy, just `zip` and a comprehension or `sum`.
--- starter
def accuracy(preds, labels):
    # Fraction of predictions that match their label.
    pass
--- solution
def accuracy(preds, labels):
    if not labels:
        return 0.0
    return sum(p == y for p, y in zip(preds, labels)) / len(labels)
--- tests
assert accuracy([1, 0, 1, 1], [1, 1, 1, 0]) == 0.5, "Two of four predictions match, so accuracy is 0.5"
assert accuracy(["cat", "dog"], ["cat", "dog"]) == 1.0, "All predictions match"
assert accuracy([], []) == 0.0, "Empty input should give 0.0"
assert isinstance(accuracy([1], [0]), float), "Return a float"
--- hint
`sum(p == y for p, y in zip(preds, labels))` counts the matches, because `True` counts as 1.
:::

:::exercise
id: py-batches
title: Mini-batches with a generator
--- prompt
Write a generator `batches(items, size)` that yields consecutive lists of `size` items. The last batch may be shorter. If `drop_last=True`, skip a final batch that is shorter than `size`, as PyTorch's `DataLoader` can.
--- starter
def batches(items, size, drop_last=False):
    # Yield lists of `size` consecutive items.
    return []
--- solution
def batches(items, size, drop_last=False):
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        if drop_last and len(batch) < size:
            return
        yield batch
--- tests
import types
out = batches([1, 2, 3, 4, 5], 2)
assert isinstance(out, types.GeneratorType), "Use yield so batches() is a generator"
assert list(batches([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]], "The last batch keeps the leftover item"
assert list(batches([1, 2, 3, 4, 5], 2, drop_last=True)) == [[1, 2], [3, 4]], "drop_last should skip the short final batch"
assert list(batches([], 3)) == [], "No items, no batches"
--- hint
Loop over `range(0, len(items), size)` and slice `items[start:start + size]`.
:::

:::quiz
Q: What does `{w: i for i, w in enumerate(["b", "a"])}` produce?
- {0: 'b', 1: 'a'}
+ {'b': 0, 'a': 1}
- {'a': 0, 'b': 1}
E: `enumerate` gives (index, item) pairs, and the comprehension maps each word to its index.

Q: Why are generators useful for feeding data to a model?
+ They produce items one at a time, so the whole dataset never has to sit in memory
- They make Python code run on the GPU
- They automatically shuffle the data
E: Generators are lazy: each batch is created only when it is needed.

Q: A fraud dataset is 95% legitimate transactions. Your model scores 95% accuracy. What should you check first?
+ What the majority-class baseline scores
- Whether the model has enough layers
- Whether Python is up to date
E: Always predicting "legitimate" scores 95% here. The model may have learned nothing.
:::
