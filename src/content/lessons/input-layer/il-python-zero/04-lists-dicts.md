---
id: lists-dicts
title: Lists, Dictionaries and Friends
summary: Store many values at once. Indexing and slicing lists, comprehensions, tuples, dictionaries for lookups and counting, and sets for uniqueness.
minutes: 18
xp: 65
tags: python from zero, lists, dictionaries, data structures
added: 0.5.0
---

Data comes in collections: a column of prices, a vocabulary of words, a row of features. Python has four built-in collections, and choosing the right one makes code simpler and faster.

## Lists: ordered and changeable

```python
losses = [0.92, 0.61, 0.44, 0.39, 0.37]
```

- **Indexing** starts at 0: `losses[0]` is `0.92`. Negative indices count from the end: `losses[-1]` is `0.37`, the last item.
- **Slicing** takes a range: `losses[1:3]` is `[0.61, 0.44]`. As with `range`, the start is included and the end is not. `losses[:2]` is the first two items and `losses[-2:]` the last two.
- `len(losses)` is 5. `losses.append(0.36)` adds to the end. `sorted(losses)` returns a sorted copy.

## List comprehensions

A **comprehension** builds a new list from an old one in a single readable line:

```python
squared = [x ** 2 for x in [1, 2, 3]]          # [1, 4, 9]
passed = [s for s in scores if s >= 0.5]       # keep only some items
```

Read it as "x squared, for each x in the list". You'll see this pattern constantly in data code.

## Tuples: fixed groups

A **tuple** is like a list that can't be changed, written with round brackets: `shape = (28, 28)`. Use tuples for small groups that belong together, such as an image's height and width. You can **unpack** them: `height, width = shape`.

## Dictionaries: look things up by name

A **dictionary** maps **keys** to **values**:

```python
config = {"lr": 0.001, "epochs": 10, "optimizer": "adam"}
print(config["lr"])          # 0.001
config["epochs"] = 20        # change a value
config["dropout"] = 0.1      # add a new key
```

Looking up a key is fast, however big the dictionary is. Asking for a key that isn't there raises a `KeyError`; use `config.get("momentum", 0.9)` to supply a default instead.

Dictionaries are perfect for **counting**:

```python
counts = {}
for word in ["the", "cat", "the", "mat"]:
    counts[word] = counts.get(word, 0) + 1
# {'the': 2, 'cat': 1, 'mat': 1}
```

Loop over a dictionary's pairs with `for key, value in counts.items():`.

## Sets: unique items

A **set** keeps each value at most once and answers "is this in here?" quickly:

```python
vocab = set(["the", "cat", "the", "mat"])   # {'the', 'cat', 'mat'}
"cat" in vocab                              # True
```

## Handy loop helpers

- `enumerate` gives you the position along with each item: `for i, s in enumerate(scores):`.
- `zip` walks two lists side by side: `for x, y in zip(features, labels):`.

## Rows of data

Combine them and you can represent a dataset: a list of dictionaries, one per example.

```python
rows = [
    {"size": 54, "rooms": 2, "price": 210_000},
    {"size": 88, "rooms": 3, "price": 365_000},
]
prices = [r["price"] for r in rows]
```

That's essentially what a pandas DataFrame is, only much faster. You'll meet pandas in the next module.

:::exercise
id: py0-word-counts
title: Count words, find the most common
--- prompt
Build the first step of any text model, a word counter:

- `word_counts(text)` returns a dictionary mapping each **lower-cased** word to how many times it appears. Split the text on whitespace with `text.split()`.
- `top_k(counts, k)` returns a list of the `k` most common words, most common first. Break ties alphabetically (so `"cat"` comes before `"mat"` if they have the same count).
--- starter
def word_counts(text):
    counts = {}
    return counts


def top_k(counts, k):
    return []
--- solution
def word_counts(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return counts


def top_k(counts, k):
    ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return [word for word, _ in ordered[:k]]
--- tests
c = word_counts("The cat sat on the mat The end")
assert c.get("the") == 3, "'The' and 'the' are the same word once lower-cased"
assert c["cat"] == 1 and c["end"] == 1, "Count every word"
assert len(c) == 6, "There are six distinct words"
assert top_k(c, 1) == ["the"], "'the' is the most common"
assert top_k(c, 3) == ["the", "cat", "end"], "Ties are broken alphabetically"
assert top_k({}, 5) == [], "No words, no top words"
--- hint
For `top_k`, sort the `(word, count)` pairs with `sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))`: the minus sign puts big counts first, and the word breaks ties.
:::

:::quiz
Q: If x = [10, 20, 30, 40], what is x[-1]?
= 40
E: Negative indices count from the end; -1 is the last item.

Q: If x = [10, 20, 30, 40], what does x[1:3] give?
+ [20, 30]
- [10, 20, 30]
- [20, 30, 40]
- [10, 20]
E: Slices include the start index (1) and stop before the end index (3).

Q: What happens when you look up a key that isn't in a dictionary with d["missing"]?
+ Python raises a KeyError
- It returns None
- It returns 0
- It adds the key automatically
E: Use d.get("missing", default) when a key may be absent.

Q: What is len(set([1, 1, 2, 3, 3, 3]))?
= 3
E: A set keeps each value once: {1, 2, 3}.

Q: Which collection fits a model's settings such as {"lr": 0.001, "epochs": 10}?
+ A dictionary
- A tuple
- A set
- A list of numbers
E: Settings are looked up by name, which is exactly what dictionaries do.
:::
