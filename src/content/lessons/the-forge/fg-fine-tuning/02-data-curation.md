---
id: data-curation
title: Curating Fine-Tuning Data
summary: The data decides what a fine-tuned model learns. What makes examples good, formats and chat templates, loss masking, coverage and balance, deduplication with MinHash, decontamination, filtering and inspection.
minutes: 22
xp: 85
tags: fine-tuning, data quality, deduplication, minhash, datasets
added: 0.5.0
---

In fine-tuning, the dataset is the specification: the model learns to imitate it, flaws included. A few thousand carefully chosen examples often beat a million scraped ones. This lesson is about building the careful kind.

## What makes an example good

- **Correct**: wrong answers are learned as faithfully as right ones.
- **Consistent**: if half the examples use bullet points and half don't, the model will be inconsistent too.
- **Representative**: inputs should look like what real users send, including the messy, ambiguous and off-topic ones.
- **Demonstrating the behaviour you want**: the length, tone, reasoning style and refusals of the outputs are what you'll get back.

The cheapest quality check is also the most effective: **read a few hundred examples yourself** before training.

## Formats, templates and loss masking

- **Supervised fine-tuning** data is usually conversations: a list of messages with roles (system, user, assistant).
- **Preference data** has a prompt with a *chosen* and a *rejected* response, for preference-tuning methods.
- **Chat templates** turn messages into the exact token sequence the model was trained on, with its own special tokens marking each role. Use the model's own template. A mismatched template silently degrades results.
- **Loss masking**: usually you compute the loss only on the **assistant's tokens**. You want the model to learn to *answer*, not to predict users' questions or the system prompt.

## Coverage and balance

List the situations the model must handle (task types, topics, difficulty, languages, edge cases, refusals) and check that each has enough examples. If 80% of the data is one easy request type, the model will be best at that and weakest exactly where you need it. Balance deliberately, and give the long tail its share.

## Deduplication

Duplicates waste compute, over-weight whatever is repeated, and make the model regurgitate it verbatim.

- **Exact duplicates**: hash a normalised version of each example (lower-cased, whitespace collapsed) and keep one per hash.
- **Near-duplicates**: the same text with small edits, such as a changed date or a different signature. Compare documents as **sets of shingles** (overlapping word n-grams) using **Jaccard similarity**, $|A \cap B| / |A \cup B|$. Comparing every pair is too slow for large datasets, so use **MinHash**: hash every shingle with many different hash functions and keep the *minimum* for each. The probability that two documents share the same minimum for a given hash function equals their Jaccard similarity, so the fraction of matching minimums estimates it. **Locality-sensitive hashing** then buckets signatures so only likely pairs are compared.
- **Semantic duplicates**: the same content in different words. Cluster embeddings and keep a few representatives from each tight cluster.

## Decontamination

If test examples, or close paraphrases of them, are in the training data, your evaluation is meaningless. Before training, remove any training example that shares long n-grams with your evaluation sets, or is a near-duplicate of one. Do the same check for public benchmarks you plan to report.

## Filtering

- **Rules**: length limits, language identification, removing boilerplate, broken encodings and templated junk.
- **Model-based quality scores**: a small classifier, or an LLM judge, that rates each example. Keep the top fraction.
- **Safety and privacy**: remove personal data, credentials and toxic content you don't want reproduced.

## How much data?

Start with a few hundred high-quality examples, train, and evaluate. Then add data in steps and plot quality against dataset size. The learning curve tells you whether more data, better data or a different approach is the best next investment. When the curve flattens, more of the same won't help.

:::exercise
id: ft-minhash-dedup
title: Near-duplicates with MinHash
--- prompt
Write four functions:

- `shingles(text, k=3)`: the set of k-word shingles (tuples of k consecutive words) from the lower-cased, whitespace-split text.
- `jaccard(a, b)`: the exact Jaccard similarity of two sets (0 if both are empty).
- `minhash(shingle_set, num_perm=128, seed=0)`: a MinHash signature, a list of `num_perm` integers. Turn each shingle into a base integer `x = zlib.crc32(" ".join(shingle).encode())`. For hash function i, use `h_i(x) = (a_i * x + b_i) % P` with `P = 2**61 - 1`, where the `a_i` and `b_i` come from `random.Random(seed)`: for each i, draw `a_i = rng.randint(1, P - 1)` and then `b_i = rng.randint(0, P - 1)`. The signature entry is the minimum of `h_i` over all shingles.
- `estimate_jaccard(sig_a, sig_b)`: the fraction of positions where the two signatures are equal.
--- starter
import random
import zlib

def shingles(text, k=3):
    return set(text.lower().split())


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def minhash(shingle_set, num_perm=128, seed=0):
    return [0] * num_perm


def estimate_jaccard(sig_a, sig_b):
    return 1.0
--- solution
import random
import zlib

P = 2 ** 61 - 1

def shingles(text, k=3):
    words = text.lower().split()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def minhash(shingle_set, num_perm=128, seed=0):
    rng = random.Random(seed)
    params = []
    for _ in range(num_perm):
        a = rng.randint(1, P - 1)
        b = rng.randint(0, P - 1)
        params.append((a, b))
    xs = [zlib.crc32(" ".join(s).encode()) for s in shingle_set]
    return [min((a * x + b) % P for x in xs) for a, b in params]


def estimate_jaccard(sig_a, sig_b):
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)
--- tests
s = shingles("The cat sat on the mat")
assert s == {("the", "cat", "sat"), ("cat", "sat", "on"), ("sat", "on", "the"), ("on", "the", "mat")}, "Use overlapping k-word tuples of the lower-cased words"
assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5 and jaccard(set(), set()) == 0.0
base = "please reset my password i cannot log in to my account since yesterday evening and the reset link has expired twice already"
near = base.replace("yesterday evening", "this morning")
other = "what are your opening hours on bank holidays and do you offer click and collect for large furniture orders in the north"
A, B, C = shingles(base), shingles(near), shingles(other)
sa, sb, sc = minhash(A), minhash(B), minhash(C)
assert len(sa) == 128 and minhash(A) == sa, "Signatures must be deterministic for a given seed"
assert estimate_jaccard(sa, minhash(A)) == 1.0, "Identical documents agree everywhere"
true = jaccard(A, B)
assert abs(estimate_jaccard(sa, sb) - true) < 0.15, f"Estimate {estimate_jaccard(sa, sb):.2f} should be close to the true Jaccard {true:.2f}"
assert estimate_jaccard(sa, sc) < 0.1, "Unrelated documents should rarely share minimums"
assert minhash({("a", "b", "c"), ("b", "c", "d")}, num_perm=2) == [517648069787346770, 107775180642404093], "Draw a and b as described, and take the smallest (a·x + b) mod P over the shingles"
--- hint
For shingles, slide a window of k words over `text.lower().split()`. In `minhash`, draw all the (a, b) pairs first from one `random.Random(seed)`, then for each pair take the minimum of `(a * x + b) % P` over the shingles' crc32 values.
:::

:::quiz
Q: Why compute the fine-tuning loss only on the assistant's tokens?
+ The goal is to learn to answer, not to ask
- It halves the memory needed, because masked tokens are never processed
- Chat templates require it
- User messages contain errors
E: Loss masking focuses learning on the behaviour you want the model to produce.

Q: Two documents have shingle sets of size 40 and 50, and share 30 shingles. What is their Jaccard similarity?
= 0.5
E: |A ∩ B| / |A ∪ B| = 30 / (40 + 50 − 30) = 30 / 60 = 0.5.

Q: What does decontamination protect?
+ The validity of your test scores
- The model from toxic content in web pages
- User privacy, by removing names and addresses
- The training speed
E: Test items mustn't appear in the training data. If the model has seen the test answers, the scores measure memorisation, not ability.

Q: Your learning curve is flat between 5,000 and 20,000 examples of the same kind. What should you try next?
+ Better or more varied data, or a different approach, rather than more of the same
- Train for more epochs on the 20,000 examples
- Collect 100,000 more examples of the same kind
- Increase the learning rate
E: A flat curve says more of the same data won't help.
:::
