---
topic: language
---

:::problem
id: lang-idf
title: Inverse Document Frequency
difficulty: 1
tags: tf-idf, retrieval
answer: ln(1000/10)
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A collection has 1,000 documents, and the word "tokenizer" appears in 10 of them. Using $\text{idf} = \ln(N / \text{df})$, what is its inverse document frequency?
--- hint
$N = 1000$ and $\text{df} = 10$.
--- solution
$\ln(100) \approx 4.6$. A word in every document would get $\ln 1 = 0$. IDF makes rare, distinctive words count for more, which is why "tokenizer" says more about a document than "the" does.
:::

:::problem
id: lang-bm25-k1
title: What BM25's k1 Controls
difficulty: 2
tags: bm25, retrieval, term frequency
source: AIMLify
added: 0.5.0
--- prompt
In BM25, a term's contribution grows with its count $f$ in the document as $f(k_1 + 1)/(f + k_1 \cdot \text{norm})$. What happens as $k_1 \to 0$, and as $k_1$ grows large?
--- choices
+ With $k_1 \to 0$ only whether the term appears matters; with large $k_1$ the contribution keeps growing almost linearly with the count
- With $k_1 \to 0$ the count matters linearly; with large $k_1$ only presence matters
- $k_1$ controls document length normalisation only
- $k_1$ has no effect on the ranking
--- hint
Plug $k_1 = 0$ into the formula.
--- solution
At $k_1 = 0$ the fraction is 1 whenever $f > 0$: a binary model. As $k_1$ grows, saturation comes later and repeated terms keep adding weight. Typical values around 1.2 to 2 say that the first few mentions matter most, which suits most text, where repetition is weak evidence.
:::

:::problem
id: lang-zipf
title: Zipf's Law and Vocabularies
difficulty: 2
tags: zipf's law, vocabulary, tokenisation
source: Classic
added: 0.5.0
--- prompt
In most text, a word's frequency is roughly inversely proportional to its rank (Zipf's law). What does that imply for building a vocabulary of whole words?
--- choices
+ Rare words never run out, so some will always be missing
- All words are about equally common, so any sample of them will do
- A vocabulary of 100 words covers almost all the text in a language
- Rare words can be safely ignored, because they never matter
--- hint
What happens to the long tail when you see new text?
--- solution
The head of the distribution is small and the tail never ends: new names, typos, compounds and technical terms keep appearing, and rare words often carry the most meaning. Subword tokenisers such as BPE keep frequent words whole and split rare ones into pieces, so every string can be represented with a fixed vocabulary.
:::

:::problem
id: lang-tokens-per-word
title: Words into Tokens
difficulty: 1
tags: tokenisation, napkin math
answer: 3000/0.75
tolerance: 15%
source: Rule of thumb
added: 0.5.0
--- prompt
For English text and a typical modern tokenizer, one token is about three-quarters of a word. Roughly how many tokens is a 3,000-word document?
--- hint
Divide the words by 0.75.
--- solution
About 4,000 tokens. The ratio varies with the tokenizer and the text: code, numbers and non-English languages often need many more tokens per word. Budget with the tokenizer you'll actually use, since context limits and prices are counted in tokens.
:::

:::problem
id: lang-tokenizer-fairness
title: The Same Text in Another Language
difficulty: 2
tags: tokenisation, multilingual, cost
source: AIMLify
added: 0.5.0
--- prompt
A support bot's prompts in one language use about three times as many tokens as the same prompts in English. Why does that happen, and why does it matter?
--- choices
+ The tokenizer learned mostly from English; the others pay more and wait longer
- That language has longer words, so there's nothing to fix, and only the invoice looks different
- Token counts don't affect cost or quality
- The model translates everything into English first
--- hint
BPE merges the pairs that were most frequent in the tokenizer's training data.
--- solution
Merges learned mostly from English leave other scripts and languages split into short pieces. The effects are real: higher cost per message, slower responses, shorter effective context and often lower quality. Larger, more multilingual vocabularies and tokenizers trained on balanced data narrow the gap.
:::

:::problem
id: lang-bigram-estimate
title: Estimating a Bigram Probability
difficulty: 1
tags: n-gram models, maximum likelihood
answer: 30/600
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
In a corpus, "the" appears 600 times and the pair "the cat" 30 times. What is the maximum likelihood estimate of $P(\text{cat} \mid \text{the})$?
--- hint
Count of the pair over count of the first word.
--- solution
$30 / 600 = 0.05$. Maximum likelihood gives zero probability to any pair never seen in training, so a single unseen pair in the test text makes the probability of the whole text zero and its perplexity infinite. Smoothing and backoff move some probability to unseen events.
:::

:::problem
id: lang-unseen-ngrams
title: Why N-gram Models Need Smoothing
difficulty: 2
tags: n-gram models, smoothing, perplexity
source: AIMLify
added: 0.5.0
--- prompt
A trigram model trained with plain counts is evaluated on new text and its perplexity is infinite. Why, and what fixes it?
--- choices
+ An unseen trigram got probability 0; smoothing fixes it
- The test text is too long; scoring it sentence by sentence fixes it
- The model has too many parameters; dropping rare trigrams fixes it
- Perplexity is always infinite for trigram models
--- hint
What is $\log 0$?
--- solution
One zero is enough to make the perplexity infinite. The number of possible trigrams is enormous, so most valid ones never appear in any training corpus. Methods such as Kneser–Ney smoothing redistribute probability from seen to unseen events, using how many different contexts a word appears in. Neural language models avoid the problem by sharing statistical strength through embeddings.
:::

:::problem
id: lang-skipgram
title: What Skip-Gram Actually Trains
difficulty: 3
tags: word embeddings, word2vec, negative sampling
source: AIMLify
added: 0.5.0
--- prompt
Skip-gram with negative sampling is often described as "predicting context words". What does it actually optimise?
--- choices
+ A classifier that tells real word pairs from random ones
- A softmax over the whole vocabulary for every position in the text
- The reconstruction error of each sentence after compressing it
- The distance between each word and the average of its sentence
--- hint
Negative sampling replaces an expensive softmax with something cheaper.
--- solution
The classifier is logistic, and its score is the dot product of the two words' vectors. Each true pair should get a high dot product and each sampled negative a low one. Words that appear in similar contexts end up with similar vectors, because they must score highly against the same context words. Levy and Goldberg showed the result is closely related to factorising a shifted matrix of pointwise mutual information.
:::

:::problem
id: lang-lstm-gates
title: Why LSTMs Remember Longer
difficulty: 2
tags: rnns, lstm, vanishing gradients
source: AIMLify
added: 0.5.0
--- prompt
Why can an LSTM learn dependencies over longer distances than a plain recurrent network?
--- choices
+ Its cell state is updated by adding, which lets gradients survive many steps
- It has more parameters, so it can store a separate copy of every input it has seen so far
- It processes the sequence backwards
- It uses a larger learning rate
--- hint
Think about what happens to a gradient multiplied by the same matrix 100 times.
--- solution
In a plain RNN, the gradient through $T$ steps involves a product of $T$ Jacobians, which shrinks or explodes exponentially. The LSTM's cell state carries information forward additively, with the forget gate deciding what to keep, giving a path where gradients survive. Transformers removed the problem differently, by connecting every position to every other directly.
:::

:::problem
id: lang-encoder-bottleneck
title: The Problem Attention First Solved
difficulty: 2
tags: seq2seq, attention, history
source: AIMLify
added: 0.5.0
--- prompt
Early encoder–decoder translation models compressed the whole source sentence into one fixed-length vector. What happened to their translations, and what fixed it?
--- choices
+ Long sentences suffered; attention to every encoder state fixed it
- Short sentences suffered; padding them all to the same length fixed it
- Every sentence suffered equally; beam search with a wide beam fixed it
- Larger vocabularies fixed the problem
--- hint
How much can one vector of a few hundred numbers hold about a 50-word sentence?
--- solution
Bahdanau, Cho and Bengio (2015) added attention so the decoder computes a fresh weighted summary of the encoder states for every output word. That removed the bottleneck and gave interpretable alignments, and it led directly to the Transformer, which kept the attention and dropped the recurrence.
:::

:::problem
id: lang-bleu-limits
title: What BLEU Misses
difficulty: 2
tags: evaluation, bleu, machine translation
source: AIMLify
added: 0.5.0
--- prompt
A translation system's BLEU score rises by 1 point, but human raters prefer the old system. Which explanation is most plausible?
--- choices
+ BLEU only counts matching words and phrases
- BLEU measures fluency directly, so the raters must be wrong
- Human raters can't judge translations as reliably as a formula
- BLEU only works for English, and this system translates into others
--- hint
A good translation can use entirely different words from the reference.
--- solution
It rewards matching the references' wording, and can miss fluency, meaning and valid paraphrases. BLEU is the geometric mean of n-gram precisions with a brevity penalty, computed against one or a few references. It works best for comparing similar systems over large test sets and is unreliable for single sentences or small differences. Learned metrics and human evaluation are used to confirm real improvements.
:::

:::problem
id: lang-bio-tags
title: Tagging Entities with BIO Labels
difficulty: 2
tags: named entity recognition, sequence labelling
source: AIMLify
added: 0.5.0
--- prompt
In the sentence "New York University hired Ada", a named entity tagger uses BIO labels. Which tagging marks "New York University" as one organisation and "Ada" as a person?
--- choices
+ B-ORG I-ORG I-ORG O B-PER
- B-LOC I-LOC B-ORG O B-PER
- I-ORG I-ORG I-ORG O I-PER
- B-ORG B-ORG B-ORG O B-PER
--- hint
B starts an entity, I continues it, O is outside any entity.
--- solution
B-ORG opens the organisation, I-ORG continues it, and a new B starts each new entity. Three B-ORG tags would mean three separate organisations. Entity-level evaluation counts a prediction as correct only when the type and both boundaries match exactly, so a tagger that labels only "York University" gets no credit for that entity.
:::

:::problem
id: lang-dense-misses-codes
title: Dense Retrieval and Product Codes
difficulty: 2
tags: retrieval, embeddings, hybrid search
source: AIMLify
added: 0.5.0
--- prompt
A support search engine uses dense embeddings. Searches for error codes like "E-4012" return pages about other error codes. What is the most reliable fix?
--- choices
+ Combine the dense results with keyword search, which matches exact codes
- A bigger embedding model, which has enough dimensions to give every error code its own direction
- Removing codes from the documents
- Lowering the similarity threshold
--- hint
Embeddings capture meaning; error codes are arbitrary strings.
--- solution
Embedding models map "E-4012" and "E-4013" to nearly the same place because they look alike and mean similar things. Exact-match retrieval handles identifiers, names and rare terms precisely. Fusing the two ranked lists, for example with reciprocal rank fusion, gets the strengths of both.
:::

:::problem
id: lang-wer-normalisation
title: WER Depends on Normalisation
difficulty: 2
tags: speech recognition, wer, evaluation
source: AIMLify
added: 0.5.0
--- prompt
Two speech recognisers are compared on the same audio. One writes "twenty-five dollars", the other "\$25". The reference says "25 dollars". Why must WER be computed after normalising the text, and how?
--- choices
+ Formatting would count as errors; rewrite both texts the same way first
- WER is unaffected by formatting; normalising only makes the comparison run faster
- Numbers are hard to hear; use whichever system's formatting gives the lower score
- Remove all numbers from the reference
--- hint
Is "\$25" a different word from "25 dollars" for a listener?
--- solution
Case, punctuation, numbers and spelling variants are all normalised before aligning. Without normalisation, WER measures style as much as recognition, and comparisons between systems with different formatting conventions are meaningless. Published comparisons specify the normaliser used. When reporting, give the normalised WER and say how you normalised.
:::

:::problem
id: lang-mel-frames
title: Frames per Second of Audio
difficulty: 1
tags: speech, spectrograms, features
answer: 30/0.010
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
A speech model computes a log-mel spectrogram with a 25 ms window moved forward 10 ms at a time. How many frames does 30 seconds of audio produce?
--- hint
The hop, not the window length, sets the number of frames.
--- solution
$30 / 0.010 = 3{,}000$ frames (give or take one, depending on padding). Each frame summarises 25 ms, so neighbouring frames overlap. Speech encoders usually downsample further with strided convolutions, because 100 frames per second is far more than the rate of spoken words.
:::

:::problem
id: lang-beam-or-sample
title: Beam Search or Sampling?
difficulty: 2
tags: decoding, beam search, sampling
source: AIMLify
added: 0.5.0
--- prompt
For which task is beam search usually a better choice than sampling?
--- choices
+ Translating a sentence
- Writing a short story about a lighthouse
- Brainstorming product names
- A casual open-ended chat
--- hint
Beam search looks for high-probability outputs; sampling produces variety.
--- solution
There's roughly one right output, so the most probable sequence is what you want. For tasks with a narrow set of correct answers, such as translation, summarisation with references or speech recognition, finding a high-probability output works well. For open-ended generation, the most probable text tends to be bland and repetitive, so sampling with temperature, top-p or similar gives more natural and varied results.
:::

:::problem
id: lang-code-bm25
title: BM25 from Scratch
difficulty: 3
tags: bm25, retrieval, python
source: AIMLify
added: 0.5.0
--- prompt
Write `bm25(query, docs, k1=1.5, b=0.75)`. `docs` is a list of documents, each a list of tokens, and `query` a list of tokens. Return a list with one score per document:
$$\text{score}(D) = \sum_{t \in \text{query}} \text{idf}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1 L_D},$$
where $f(t, D)$ is the count of $t$ in $D$, $L_D = 1 - b + b\,|D| / \text{avgdl}$ adjusts for the document's length $|D|$ (avgdl is the average length), and $\text{idf}(t) = \ln\left(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\right)$ with $n_t$ the number of documents containing $t$. Each query token counts once per occurrence in the query.
--- starter
import math

def bm25(query, docs, k1=1.5, b=0.75):
    # TODO: this is raw term frequency, with no idf, saturation or length normalisation
    return [float(sum(d.count(t) for t in query)) for d in docs]
--- reference
import math
from collections import Counter

def bm25(query, docs, k1=1.5, b=0.75):
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    df = Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in query:
            f = tf[t]
            if f == 0:
                continue
            idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1)
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores
--- tests
import math
docs = [["gpu", "memory", "bandwidth"], ["gpu", "gpu", "gpu", "kernel"], ["cats", "and", "dogs", "and", "more", "cats"]]
s = bm25(["gpu"], docs)
idf = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)
avgdl = 13 / 3
expected0 = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / avgdl))
assert abs(s[0] - expected0) < 1e-9, "Check idf, saturation and length normalisation"
assert s[2] == 0.0, "A document without the query term scores 0"
assert s[1] < 3 * s[0], "Three mentions are worth less than three times one mention"
long_doc = ["gpu"] + ["filler"] * 50
s2 = bm25(["gpu"], [["gpu", "x"], long_doc])
assert s2[0] > s2[1], "The same count in a much longer document scores lower"
assert abs(s[1] - 0.798699) < 1e-6, "Three mentions in a document of 4 tokens: idf × 3 × 2.5 / (3 + 1.5 × (0.25 + 0.75 × 4 / avgdl))"
assert abs(bm25(["gpu", "memory", "gpu"], docs)[0] - 2.229542) < 1e-6, "Add up the query's tokens, counting a repeated token twice"
--- hint
Compute the document frequencies once, counting each term at most once per document.
--- hint
The length normalisation multiplies $k_1$ by $1 - b + b|D|/\text{avgdl}$.
--- solution
BM25 combines three ideas: rare terms matter more (idf), repeated mentions saturate ($k_1$), and long documents shouldn't win just by containing more words ($b$). The "+1" inside the logarithm keeps the idf positive even for terms in most documents, as in Lucene's version. It remains a strong baseline that dense retrievers are measured against, and a key part of hybrid search.
:::

:::problem
id: lang-code-wer
title: Word Error Rate
difficulty: 2
tags: speech recognition, edit distance, dynamic programming
source: AIMLify
added: 0.5.0
--- prompt
Write `wer(ref, hyp)`, where `ref` and `hyp` are strings. Split both on whitespace and return the minimum number of word substitutions, deletions and insertions that turn the reference into the hypothesis, divided by the number of reference words. The reference is never empty.
--- starter
def wer(ref, hyp):
    # TODO: comparing position by position misses insertions and deletions
    r, h = ref.split(), hyp.split()
    errors = sum(1 for a, b in zip(r, h) if a != b) + abs(len(r) - len(h))
    return errors / len(r)
--- reference
def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1] / len(r)
--- tests
assert wer("the cat sat on the mat", "the cat sat on the mat") == 0.0
assert abs(wer("the cat sat on the mat", "the cat sat on a mat") - 1 / 6) < 1e-12, "One substitution"
assert abs(wer("the cat sat on the mat", "cat sat on the mat") - 1 / 6) < 1e-12, "One deletion at the start must not shift every later word into an error"
assert abs(wer("a b c", "a x b c") - 1 / 3) < 1e-12, "One insertion"
assert wer("a b", "") == 1.0
assert wer("a", "b c d") == 3.0, "WER can exceed 1"
assert wer("a b c d", "a c d x") == 0.5, "One deletion and one insertion"
assert abs(wer("a b c", "c") - 2 / 3) < 1e-12 and wer("x y", "y x") == 1.0, "Two deletions; two substitutions"
assert wer("one two three four", "zero one two three four five") == 0.5, "Insertions at both ends"
--- hint
This is the Levenshtein distance between two lists of words.
--- hint
Fill a table where cell $(i, j)$ is the distance between the first $i$ reference words and the first $j$ hypothesis words.
--- solution
Edit distance by dynamic programming: each cell takes the cheapest of deleting a reference word, inserting a hypothesis word, or matching (free if the words are equal, a substitution otherwise). Comparing position by position fails as soon as one word is missing, because every later word is shifted. Keeping only the previous row of the table makes the memory linear in the hypothesis length.
:::

:::problem
id: lang-assist-bpe
title: The Assistant's BPE Merge Step
difficulty: 3
tags: tokenisation, bpe, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for one step of byte-pair encoding training. `merge_step(words)` takes a dictionary mapping each word, as a tuple of symbols, to how often it occurs in the corpus. It must find the adjacent pair of symbols that occurs most often **in the corpus** (counting each word as many times as it occurs), merge **every** occurrence of that pair in every word, reading left to right, and return `(pair, new_words)`.

The draft runs, but it has two bugs. Find and fix them.
--- assistant
from collections import Counter

def merge_step(words):
    pairs = Counter()
    for word in words:
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += 1
    best = max(pairs, key=pairs.get)
    new_words = {}
    for word, count in words.items():
        w = list(word)
        for i in range(len(w) - 1):
            if (w[i], w[i + 1]) == best:
                w[i:i + 2] = [w[i] + w[i + 1]]
                break
        new_words[tuple(w)] = count
    return best, new_words
--- reference
from collections import Counter

def merge_step(words):
    pairs = Counter()
    for word, count in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += count
    best = max(pairs, key=pairs.get)
    new_words = {}
    for word, count in words.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        new_words[tuple(out)] = new_words.get(tuple(out), 0) + count
    return best, new_words
--- tests
words = {("c", "a", "t"): 4, ("c", "a", "t", "s"): 2, ("h", "a", "t"): 3, ("c", "a", "r"): 1}
pair, new = merge_step(words)
assert pair == ("a", "t"), "Weight each word's pairs by how often the word occurs: (a, t) occurs 9 times"
assert new[("c", "at")] == 4 and new[("h", "at")] == 3 and new[("c", "at", "s")] == 2 and new[("c", "a", "r")] == 1
pair, new = merge_step({("a", "b", "a", "b"): 3, ("a", "b"): 1})
assert new[("ab", "ab")] == 3, "Merge every occurrence in a word, not just the first"
pair, new = merge_step({("a", "a", "a"): 2})
assert new == {("aa", "a"): 2}, "Overlapping pairs are merged left to right"
pair, new = merge_step({("c", "at"): 4, ("h", "at"): 3, ("c", "at", "s"): 2})
assert pair == ("c", "at") and new == {("cat",): 4, ("h", "at"): 3, ("cat", "s"): 2}, "Symbols can already be longer than one character; keep each one whole"
--- hint
A word that occurs 4 times contributes its pairs 4 times.
--- hint
What does the `break` do when a word contains the pair twice?
--- solution
Two bugs:

1. **Pairs aren't weighted by word frequency.** BPE picks the pair most frequent in the corpus, so each word's pairs must be counted as many times as the word occurs. Unweighted, rare words have as much say as common ones, and the merges stop reflecting the text.
2. **Only the first occurrence is merged.** The `break` leaves later copies of the pair unmerged, so words like "abab" end up inconsistently tokenised.

Training repeats this step until the vocabulary reaches its target size; the list of merges, in order, is the tokenizer. Real implementations update pair counts incrementally instead of recounting everything after each merge.
:::
