---
id: classic-nlp
title: "Classic NLP: Text as Features"
summary: The toolkit that came before transformers and still earns its keep. Normalising and tokenising text, bag-of-words and n-grams, TF-IDF and BM25, linear models on sparse features, n-gram language models with smoothing and perplexity, and sequence labelling with BIO tags, HMMs and CRFs.
minutes: 26
xp: 90
tags: nlp, tf-idf, bm25, n-grams, perplexity, ner, crf
added: 0.5.0
---

Large language models get the headlines, but a lot of production text processing still runs on ideas from the 1990s and 2000s. They are fast, cheap, easy to explain and hard to beat on small datasets. They are also the baseline every interviewer expects you to try first, and much of the vocabulary of modern NLP (tokens, n-grams, perplexity, tagging) comes from them.

## From raw text to tokens

Text arrives messy. A typical classic pipeline cleans it in a few steps, each a trade-off:

- **Unicode normalisation.** The same visible character can be stored in several ways ("é" as one code point, or "e" plus an accent). NFKC normalisation makes them identical.
- **Lowercasing.** It merges "The" and "the", but also "US" and "us". Named-entity tasks usually keep case.
- **Tokenisation.** Splitting on spaces fails on "don't", "U.S." and on languages written without spaces, such as Chinese and Japanese. Rule-based tokenisers (spaCy, NLTK) handle the common cases.
- **Stop words.** Very common words ("the", "of") carry little topic information and are often dropped. For sentiment, though, "not" is a stop word you badly want to keep.
- **Stemming and lemmatisation.** Stemming chops suffixes by rule ("running" → "run", but also "university" → "univers"). Lemmatisation looks words up in a dictionary to find their base form ("better" → "good"). Both shrink the vocabulary so that related forms share statistics.

Word frequencies follow **Zipf's law**: the *r*-th most common word appears roughly in proportion to $1/r$. A handful of words make up most of the text, and a long tail of rare words appears once or twice. That long tail is why vocabularies grow without limit and why rare words are hard to learn, a problem subword tokenisers later solved (see the tokens lesson).

## Bag of words and n-grams

The simplest representation forgets word order entirely. Build a vocabulary of $V$ words, and represent each document as a vector of $V$ counts. Stacked together, the documents form a **document-term matrix**: wide (often 100,000 columns or more) and almost entirely zeros, so it is stored as a sparse matrix.

Throwing away order loses meaning: "dog bites man" and "man bites dog" get the same vector. **N-grams** bring some of it back by counting pairs (bigrams) and triples (trigrams) of consecutive words as extra features. The bigram "not good" carries sentiment that the unigrams "not" and "good" do not.

N-grams multiply the vocabulary. The **hashing trick** caps it: hash each feature to one of, say, $2^{20}$ columns and accept the occasional collision. No vocabulary needs to be stored, which also makes it easy to handle new words in a streaming system.

## TF-IDF

Raw counts let frequent words dominate. **TF-IDF** reweights each count by how informative the word is across the collection:

$$\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \log \frac{N}{\text{df}(t)}$$

Here $\text{tf}(t, d)$ is how often term $t$ appears in document $d$, $N$ is the number of documents, and $\text{df}(t)$ is the number of documents containing $t$. A word in every document gets weight zero, and a word found in only a few gets a large weight. Each document vector is then usually scaled to unit length, so long documents don't win by sheer size, and documents are compared by cosine similarity.

Libraries add small variations. scikit-learn's default uses a smoothed version, as if one extra document contained every term:

$$\text{idf}(t) = \ln \frac{1 + N}{1 + \text{df}(t)} + 1$$

Another common option, **sublinear tf**, replaces a count $c$ with $1 + \log c$, so the tenth mention of a word adds less than the first.

### BM25

Search engines refined TF-IDF into **BM25**, still the standard keyword-ranking function and the "sparse" half of hybrid search in RAG systems. It changes two things:

- **Saturation.** A term's contribution grows with its count but levels off, controlled by a parameter $k_1$ (typically 1.2 to 2).
- **Length normalisation.** Matches in a long document count for less than in a short one, controlled by $b$ (typically 0.75).

BM25 has no training step and works in any language with a tokeniser. On zero-shot retrieval benchmarks it remains a stubbornly strong baseline, and early neural retrievers often lost to it outside the domain they were trained on.

## Linear models on sparse features

Feed TF-IDF vectors (with unigrams and bigrams) into **logistic regression** or a **linear SVM** and you have a classifier that:

- trains in seconds on a laptop and predicts in microseconds;
- copes with hundreds of thousands of features thanks to L2 regularisation;
- explains itself: the largest positive and negative coefficients are the words that push towards each class.

**Multinomial naive Bayes** is even simpler and does well with very little data. A well-known trick combines the two: scale the features by naive Bayes log-count ratios, then train a linear model on them.

For spam filtering, topic labelling, intent detection and routing tickets, this setup is the baseline to beat. A fine-tuned transformer will usually win, but sometimes only by a few points, at a hundred times the cost.

## N-gram language models

A language model assigns probabilities to text. An **n-gram model** assumes each word depends only on the $n - 1$ words before it, and estimates those probabilities by counting:

$$P(w_i \mid w_{i-2}, w_{i-1}) = \frac{c(w_{i-2}, w_{i-1}, w_i)}{c(w_{i-2}, w_{i-1})}$$

The Temperature & Sampling lab is exactly this kind of model, built from characters instead of words.

Counting has a fatal flaw: any n-gram missing from the training text gets probability zero, so one unseen phrase makes a whole sentence impossible. **Smoothing** moves a little probability onto unseen events:

- **Add-k (Laplace) smoothing** adds a small count to everything. It is simple but takes too much mass from frequent events.
- **Backoff and interpolation** fall back to shorter contexts (bigram, then unigram) when the longer one is rare.
- **Kneser–Ney smoothing**, the best classic method, backs off to a *continuation* probability: how many different contexts a word follows. "Francisco" is common, but almost always after "San", so it is a poor guess after an unfamiliar word.

Language models are compared by **perplexity**, the exponential of the average negative log-probability per token on held-out text:

$$\text{PPL} = \exp\Big(-\frac{1}{N} \sum_{i=1}^{N} \log P(w_i \mid \text{context})\Big)$$

A perplexity of 50 means the model is, on average, as uncertain as if it were choosing uniformly among 50 words. This is the same quantity as the cross-entropy loss used to train LLMs, just exponentiated, and it only allows fair comparisons between models that use the same tokeniser.

## Sequence labelling

Many tasks assign a label to every token:

- **Part-of-speech tagging:** noun, verb, adjective…
- **Named-entity recognition (NER):** people, organisations, places, dates.

Entities span several tokens, so NER uses **BIO tags**: B- marks the first token of an entity, I- the tokens inside it, and O everything else.

| Token | Ada | Lovelace | visited | New | York |
|---|---|---|---|---|---|
| Tag | B-PER | I-PER | O | B-LOC | I-LOC |

Two classic models assign the tags:

- A **hidden Markov model (HMM)** is generative: hidden tags form a Markov chain, and each tag emits a word.
- A **conditional random field (CRF)** is discriminative. It scores whole tag sequences using any features you like (capitalisation, suffixes, neighbouring words) and learns which tag transitions are plausible. It knows, for example, that I-LOC can't follow B-PER.

Both find the best tag sequence with the **Viterbi algorithm**, a dynamic programme that runs in time linear in the sentence length. Neural taggers kept the idea: a BiLSTM-CRF, and later a BERT encoder with a classification layer on each token.

NER is scored at the level of whole entities, not tokens. A prediction counts only if both its span and its type exactly match the truth, and precision, recall and F1 are computed over entities.

## When classic NLP still wins

- **Small labelled datasets** without a good pretrained model for your domain or language.
- **Tight latency or cost budgets**, such as millions of documents per hour on CPUs.
- **Auditable decisions**, where you must show which words drove a prediction.
- **Keyword search**, where BM25 is still part of almost every production retrieval system.
- **Baselines.** Before you fine-tune anything, a TF-IDF model tells you how hard the problem really is. If a transformer barely beats it, look for problems with your data.

:::exercise
id: nlp-tfidf
title: TF-IDF from scratch
--- prompt
Finish `tfidf(docs)` so that it matches scikit-learn's `TfidfVectorizer` with its default settings.

The starter already tokenises each document the way scikit-learn does (lowercase, then words of two or more letters or digits), builds the sorted vocabulary and counts the terms. You need to:

1. Weight each count by the smoothed IDF, $\ln \frac{1 + N}{1 + \text{df}} + 1$, where $N$ is the number of documents and $\text{df}$ is the number of documents that contain the term.
2. Scale each row to unit L2 length. Leave all-zero rows as zeros.

Return `(vocab, X)`, where `X` is a NumPy array with one row per document.
--- starter
import re
import numpy as np


def tokenize(doc):
    return re.findall(r"(?u)\b\w\w+\b", doc.lower())


def tfidf(docs):
    tokens = [tokenize(d) for d in docs]
    vocab = sorted({t for doc in tokens for t in doc})
    index = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(docs), len(vocab)))
    for row, doc in enumerate(tokens):
        for t in doc:
            X[row, index[t]] += 1
    # TODO: weight by smoothed IDF, then scale each row to unit length
    return vocab, X
--- solution
import re
import numpy as np


def tokenize(doc):
    return re.findall(r"(?u)\b\w\w+\b", doc.lower())


def tfidf(docs):
    tokens = [tokenize(d) for d in docs]
    vocab = sorted({t for doc in tokens for t in doc})
    index = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(docs), len(vocab)))
    for row, doc in enumerate(tokens):
        for t in doc:
            X[row, index[t]] += 1
    n = len(docs)
    df = (X > 0).sum(axis=0)
    X = X * (np.log((1 + n) / (1 + df)) + 1)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return vocab, X / np.where(norms == 0, 1, norms)
--- tests
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "The cat sat on the mat.",
    "The dog sat on the log.",
    "Cats and dogs: the eternal rivalry!",
    "A mat, a log, a cat and a dog.",
    "",
]
vocab, X = tfidf(docs)
X = np.asarray(X, dtype=float)
ref = TfidfVectorizer()
R = ref.fit_transform(docs).toarray()
assert list(vocab) == list(ref.get_feature_names_out()), "The vocabulary should be the sorted unique tokens"
assert X.shape == R.shape, f"Expected shape {R.shape}, got {X.shape}"
assert np.allclose(np.linalg.norm(X[:4], axis=1), 1), "Each non-empty row should have unit L2 length"
assert np.allclose(X[4], 0), "A document with no tokens stays all zeros"
assert np.allclose(X, R), "Weights should be count × (ln((1 + N) / (1 + df)) + 1), then each row scaled to unit length"

more = ["red red red blue", "blue green", "green green yellow", "red blue green yellow", "the end of the list"]
v2, X2 = tfidf(more)
assert np.allclose(np.asarray(X2, dtype=float), TfidfVectorizer().fit_transform(more).toarray())
--- hint
Document frequency is the number of rows where a term's count is above zero: `(X > 0).sum(axis=0)`. Multiply the whole matrix by the IDF row vector, then divide each row by its norm, using 1 in place of a zero norm.
:::

:::quiz
Q: A collection has 10,000 documents and the word "transformer" appears in 100 of them. Using idf = ln(N / df), what is its IDF?
= 4.605 ~ 1%
E: ln(10,000 / 100) = ln(100) ≈ 4.61.

Q: Why add bigrams to a bag-of-words sentiment classifier?
+ They keep phrases such as "not good"
- They make the feature matrix smaller, so it trains faster
- They replace TF-IDF weighting
- They let the model read whole sentences in order
E: The separate words don't carry the meaning of such a phrase. Bigrams restore a little local word order at the cost of many more features.

Q: A language model gives the four tokens of a test text probabilities 0.1, 0.5, 0.25 and 0.2. What is its perplexity on that text?
= 4.47 ~ 1%
E: The product is 0.0025, and perplexity is 0.0025^(−1/4) = 400^(1/4) ≈ 4.47.

Q: In BIO tagging of "She flew to New York", which tag does "York" get?
+ I-LOC
- B-LOC
- O
- B-PER
E: "New" starts the location (B-LOC) and "York" continues it (I-LOC).

Q: An unsmoothed trigram model meets a trigram in the test text that never appeared in training. What happens to its perplexity?
+ It becomes infinite, because the whole text gets probability zero
- Nothing, unseen trigrams are skipped
- It drops, because rare events are informative
- It doubles
E: That's why every practical n-gram model uses smoothing or backoff.

Q: A team has 2,000 labelled support tickets in 12 categories. Predictions must run on a CPU in under 5 ms and be explainable to auditors. What should they try first?
+ TF-IDF features with logistic regression
- Fine-tuning a 7-billion-parameter language model
- k-means clustering on the raw text
- An n-gram language model per category, trained without smoothing
E: It's fast and interpretable, and makes a baseline any heavier model has to beat.
:::
