---
id: embeddings
title: Embeddings
summary: Turning words, users and products into vectors whose geometry means something, from one-hot to word2vec to the embedding layers inside every modern model.
minutes: 18
xp: 70
tags: embeddings, word2vec, representation learning
---

Neural networks need numbers, but much of the world comes as discrete symbols: words, product IDs, user IDs, zip codes. **Embeddings** map each symbol to a dense vector of learned numbers, so that similar things end up close together. They are everywhere: the first layer of every language model, the core of recommender systems, and the index of every semantic search engine.

## From one-hot to dense vectors

The naive encoding is **one-hot**: a vocabulary of 50,000 words becomes 50,000-dimensional vectors that are all zero except for a single 1. Every word is equally far from every other, so "cat" is no closer to "kitten" than to "carburettor", and the vectors are huge.

An **embedding table** is a learned matrix $E$ of shape (vocabulary size × $d$), with $d$ typically 64–4,096. Looking up a word's row is the same as multiplying its one-hot vector by $E$, just much faster. The rows start random and are trained by backpropagation along with the rest of the network.

## Learning from context

"You shall know a word by the company it keeps," wrote the linguist J. R. Firth in 1957. If two words keep turning up in the same surroundings, they probably mean something similar. **word2vec** (2013) turned that into a training task: in the **skip-gram** version, use each word to predict the words around it. To succeed, words with similar contexts must get similar vectors. The resulting geometry captured relationships such as

$$\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}.$$

The lab builds embeddings from co-occurrence counts on a tiny corpus, an older method with the same core intuition:

:::widget embeddings
:::

## Embeddings everywhere

- **Language models** learn token embeddings as their first layer, then refine them through every transformer layer into **contextual** embeddings: "bank" in "river bank" and "bank account" end up different.
- **Sentence and document embeddings** (from models trained with contrastive objectives) power semantic search and retrieval-augmented generation.
- **Recommenders** learn user and item embeddings, so a user's affinity for an item is roughly the dot product of their vectors.
- **Images, audio and text** can share one space (as in CLIP), so a text query can find a matching image.

## Practical notes

- Similarity is usually measured with **cosine similarity** on normalised vectors.
- Embeddings inherit the **biases** of their training data. Associations between gender and professions in word embeddings were an early, much-studied example, so evaluate before deploying.
- Rare IDs get poor embeddings because they're seen rarely. Hashing, shared fallback buckets, or content features help with the long tail and with **cold start**.

:::exercise
id: dl-skipgram-pairs
title: Skip-gram training pairs
--- prompt
Write `skipgram_pairs(tokens, window)` that returns every `(center, context)` pair where `context` is within `window` positions of `center` (on either side, excluding the center itself), in order of center position and then context position. Then write `embed_mean(tokens, vocab, E)` that looks up each token's row in the embedding matrix `E` using the dict `vocab` (token → row index) and returns the mean vector (a simple sentence embedding).
--- starter
import numpy as np

def skipgram_pairs(tokens, window=2):
    return []

def embed_mean(tokens, vocab, E):
    return np.zeros(E.shape[1])
--- solution
import numpy as np

def skipgram_pairs(tokens, window=2):
    pairs = []
    for i, c in enumerate(tokens):
        for j in range(max(0, i - window), min(len(tokens), i + window + 1)):
            if j != i:
                pairs.append((c, tokens[j]))
    return pairs

def embed_mean(tokens, vocab, E):
    E = np.asarray(E, dtype=float)
    return E[[vocab[t] for t in tokens]].mean(axis=0)
--- tests
import numpy as np
pairs = skipgram_pairs(["the", "cat", "sat"], window=1)
assert pairs == [("the", "cat"), ("cat", "the"), ("cat", "sat"), ("sat", "cat")], f"Got {pairs}"
assert len(skipgram_pairs(list("abcde"), window=2)) == 14, "Five tokens with window 2 give 2 + 3 + 4 + 3 + 2 = 14 pairs"
vocab = {"cat": 0, "dog": 1, "car": 2}
E = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
assert np.allclose(embed_mean(["cat", "dog"], vocab, E), [0.9, 0.1]), "The mean of the cat and dog rows"
--- hint
For each position `i`, loop `j` from `max(0, i - window)` to `min(len, i + window + 1)` and skip `j == i`. For the mean, index `E` with the list of row ids.
:::

:::quiz
Q: What is the main problem with one-hot encodings of words?
+ Every pair of words is equally dissimilar
- They can't represent rare words, which are left out of the vocabulary
- They require a GPU
E: One-hot vectors are orthogonal, so they carry no notion of similarity. They're also huge and sparse.

Q: Multiplying a one-hot vector by an embedding matrix E is equivalent to…
+ Selecting one row of E
- Summing all rows of E
- Transposing E
E: That's why embedding layers are implemented as fast table lookups.

Q: What objective did word2vec's skip-gram model train on?
+ Predicting the words around each word
- Predicting the next sentence
- Classifying documents by topic
E: Words used in similar contexts end up with similar vectors.

Q: How do contextual embeddings in a transformer differ from word2vec embeddings?
+ A word's vector depends on its context
- They are always smaller, as they share dimensions
- They ignore word order, unlike word2vec's window
E: "Bank" near "river" and near "account" ends up with different representations after the attention layers.
:::
