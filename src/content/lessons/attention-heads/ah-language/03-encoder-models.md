---
id: encoder-models
title: "Encoder Models: BERT and Its Family"
summary: Bidirectional encoders for understanding text. Masked language modelling and the 80/10/10 rule, BERT's input format, fine-tuning for classification, token labelling and extractive question answering, what RoBERTa, DistilBERT, ELECTRA, DeBERTa and ModernBERT changed, and when an encoder beats an LLM.
minutes: 26
xp: 90
tags: bert, encoders, masked-language-modelling, fine-tuning, electra, deberta
added: 0.5.0
---

A decoder-only language model reads text left to right, because it has to generate the next word. Many tasks don't generate anything. Spam or not? Which product is this review about? Where in this contract is the termination date? For these, it helps to see the whole sentence at once, the words after a position as well as before it.

That is what an **encoder** does. BERT (2018) showed that one bidirectional encoder, pretrained on raw text and then lightly fine-tuned, could top a wide range of language-understanding benchmarks at once. Its descendants are still workhorses in production, classifying, tagging, embedding and reranking billions of texts every day at a fraction of an LLM's cost.

## Masked language modelling

A bidirectional model can't be trained to predict the next word: it would simply look at it. BERT instead learns by filling in blanks, a task called **masked language modelling (MLM)**:

1. Choose 15% of the tokens in each sequence at random.
2. Of the chosen tokens, replace 80% with a special `[MASK]` token, replace 10% with a random token, and leave 10% unchanged.
3. Train the model to predict the original token at every chosen position. The other 85% of positions are not scored.

Why not mask every chosen token? `[MASK]` never appears when the model is later fine-tuned or used, so a model that only learned about `[MASK]` positions would face unfamiliar inputs. The random and unchanged tokens mean any position *might* be a test, so the model must build a good representation of every token, including ones it can see.

BERT also had a second task, **next sentence prediction**: given two segments, decide whether the second really followed the first. Later work found it added little, and most successors dropped it.

## Inputs and outputs

BERT's input looks like this:

`[CLS] the movie was great [SEP] i loved it [SEP]`

- Text is split into subword tokens with WordPiece, from a vocabulary of about 30,000. Pieces that continue a word start with `##`, as in `play ##ing`.
- `[CLS]` starts every sequence. Its final vector is a summary used for classification.
- `[SEP]` ends each segment, and a learned **segment embedding** marks whether a token belongs to the first or second segment.
- Learned position embeddings allow up to 512 tokens.

BERT-base has 12 layers, a width of 768 and 110 million parameters. BERT-large has 24 layers, a width of 1,024 and 340 million.

## Fine-tuning for real tasks

Fine-tuning adds a small layer on top of the pretrained encoder and trains everything on labelled data for a few epochs. The original recipe still works well: a learning rate between 2 × 10⁻⁵ and 5 × 10⁻⁵, batches of 16 or 32, and 2 to 4 epochs with a short warm-up. On small datasets, results vary from run to run, so try a few random seeds.

The head depends on the task:

- **Sequence classification** (sentiment, topic, spam). Put a linear layer on the `[CLS]` vector, or on the average of all the token vectors.
- **Sentence pairs** (does this sentence follow from that one? are these questions duplicates?). Feed both sentences together, separated by `[SEP]`, so that attention can compare them word by word. This is the *cross-encoder* pattern, also used for reranking search results.
- **Token classification** (NER, part-of-speech tags). Put a linear layer on every token. Subword pieces need care: the usual convention puts each word's label on its first piece and excludes the other pieces from the loss (Hugging Face marks them with the label −100).
- **Extractive question answering.** Given a question and a passage, predict the answer as a span of the passage. The model learns two vectors that score every passage token as a possible *start* and a possible *end*, and returns the best pair with the start before the end and a sensible length.

## The BERT family

BERT set off years of improvements. The most influential:

| Model | Year | Main change |
|---|---|---|
| RoBERTa | 2019 | Same architecture, trained much longer on 10× the data, with masks redrawn every epoch and no next-sentence task |
| ALBERT | 2019 | Shares weights across layers and factorises the embeddings, for far fewer parameters |
| DistilBERT | 2019 | Distilled from BERT: 40% smaller and 60% faster, keeping about 97% of its benchmark performance |
| XLM-R | 2019 | One encoder for 100 languages, trained on 2.5 TB of web text |
| ELECTRA | 2020 | Replaced-token detection instead of masking |
| DeBERTa | 2020 | Disentangled attention over content and relative position |
| ModernBERT | 2024 | A modern recipe: rotary positions, 8,192-token context, 2 trillion training tokens including code |

**ELECTRA** deserves a closer look. A small generator, itself a tiny masked language model, fills in the masked positions with plausible guesses. The main model, the *discriminator*, then predicts for **every** token whether it is original or replaced. BERT learns from only the 15% of positions it masked. ELECTRA learns from all of them, so it reaches the same quality with much less compute: a small ELECTRA trained on one GPU for four days outscored the original GPT.

**DeBERTa** represents each token with two vectors, one for its content and one for its relative position, and computes attention from content-to-content, content-to-position and position-to-content terms. It was the first single model to beat the human baseline on the SuperGLUE benchmark, and its third version adopted ELECTRA-style training.

**ModernBERT** brought the architectural lessons of LLMs back to encoders: rotary position embeddings, gated activations, attention that alternates between local windows and the full sequence, and skipping padding tokens during computation. It handles long documents and code far better than the 2018 originals, and is faster too.

## Encoder or LLM?

Choose a **fine-tuned encoder** when:

- the task is classification, tagging, extraction, retrieval or reranking;
- you have, or can create, a few thousand labelled examples;
- volume is high, or latency matters: an encoder of 100 to 400 million parameters is tens to hundreds of times cheaper per prediction than a large LLM;
- you need stable, calibrated scores rather than generated text.

Choose an **LLM** when you have little or no labelled data, the task needs generation, reasoning or world knowledge, or requirements change too fast to retrain.

The two combine well. A popular pattern uses an LLM to label tens of thousands of examples, has people review a sample, and fine-tunes a small encoder on the result. You get most of the LLM's accuracy at a sliver of its serving cost (see the lesson on synthetic data and distillation).

:::exercise
id: bert-masking
title: BERT's masking recipe
--- prompt
Write `mask_tokens(ids, rng, vocab_size, mask_id, special_ids, p=0.15)` to prepare a batch for masked language modelling.

- `ids` is an integer array of token ids, of any shape. `rng` is a NumPy `Generator`.
- Choose each token independently with probability `p`, but never choose a token whose id is in `special_ids` (such as `[CLS]`, `[SEP]` or padding).
- For each chosen token: with probability 0.8 replace it with `mask_id`, with probability 0.1 replace it with a random id drawn uniformly from `0` to `vocab_size - 1`, and otherwise leave it unchanged.
- Return `(inputs, labels)`, both the same shape as `ids`. `inputs` is the corrupted batch. `labels` holds the original id at chosen positions and −100 everywhere else.

Use vectorised NumPy rather than Python loops.
--- starter
import numpy as np


def mask_tokens(ids, rng, vocab_size, mask_id, special_ids, p=0.15):
    ids = np.asarray(ids)
    inputs = ids.copy()
    labels = np.full(ids.shape, -100)
    chosen = rng.random(ids.shape) < p
    labels[chosen] = ids[chosen]
    inputs[chosen] = mask_id
    return inputs, labels
--- solution
import numpy as np


def mask_tokens(ids, rng, vocab_size, mask_id, special_ids, p=0.15):
    ids = np.asarray(ids)
    inputs = ids.copy()
    labels = np.full(ids.shape, -100)
    chosen = (rng.random(ids.shape) < p) & ~np.isin(ids, list(special_ids))
    labels[chosen] = ids[chosen]
    action = rng.random(ids.shape)
    to_mask = chosen & (action < 0.8)
    to_random = chosen & (action >= 0.8) & (action < 0.9)
    inputs[to_mask] = mask_id
    inputs[to_random] = rng.integers(0, vocab_size, size=int(to_random.sum()))
    return inputs, labels
--- tests
import numpy as np

V, PAD, CLS, SEP, MASK = 1000, 0, 1, 2, 3
special = {PAD, CLS, SEP}
ids = np.random.default_rng(0).integers(10, V, size=(400, 512))
ids[:, 0] = CLS
ids[:, 300] = SEP
ids[:, 301:] = PAD
inputs, labels = mask_tokens(ids, np.random.default_rng(1), V, MASK, special)
inputs, labels = np.asarray(inputs), np.asarray(labels)
assert inputs.shape == ids.shape and labels.shape == ids.shape, "Return arrays with the same shape as ids"
chosen = labels != -100
is_special = np.isin(ids, list(special))
assert not (chosen & is_special).any(), "Never choose [CLS], [SEP] or padding"
assert np.array_equal(labels[chosen], ids[chosen]), "Labels hold the original token at chosen positions"
assert np.array_equal(inputs[~chosen], ids[~chosen]), "Positions that weren't chosen must stay unchanged"
rate = chosen.sum() / (~is_special).sum()
assert 0.14 < rate < 0.16, f"About 15% of ordinary tokens should be chosen; got {rate:.3f}"
masked = (inputs[chosen] == MASK).mean()
kept = (inputs[chosen] == ids[chosen]).mean()
other = 1 - masked - kept
assert 0.78 < masked < 0.82, f"About 80% of chosen tokens should become [MASK]; got {masked:.3f}"
assert 0.085 < kept < 0.115, f"About 10% of chosen tokens should stay unchanged; got {kept:.3f}"
assert 0.085 < other < 0.115, f"About 10% of chosen tokens should become a random token; got {other:.3f}"
assert inputs.min() >= 0 and inputs.max() < V, "Random tokens must be valid ids"
replaced = inputs[chosen & (inputs != ids) & (inputs != MASK)]
assert len(np.unique(replaced)) > 600, "Draw a separate random token for each position"
--- hint
Combine two random draws. The first decides which tokens are chosen; exclude specials with `np.isin`. The second, a uniform number per position, splits the chosen ones: below 0.8 means mask, 0.8 to 0.9 means a random token, and the rest stay unchanged. `rng.integers(0, vocab_size, size=n)` draws the random ids.
:::

:::quiz
Q: In a 512-token sequence (ignoring special tokens), about how many tokens does BERT's recipe replace with [MASK]?
= 61.4 ~ 2
E: 512 × 0.15 = 76.8 tokens are chosen, and 80% of those, about 61, become [MASK].

Q: Why doesn't BERT replace every chosen token with [MASK]?
+ Real inputs never contain [MASK]
- To make pretraining faster, as fewer tokens are hidden
- Because random tokens are easier to predict
- So that the vocabulary stays under 30,000 tokens
E: The model must also learn good representations of ordinary tokens, any of which might be a test. Leaving some chosen tokens unchanged or random narrows the gap between pretraining and fine-tuning.

Q: What makes ELECTRA more compute-efficient than BERT?
+ It learns from every position, not just the masked 15%
- It uses a smaller vocabulary, so that the output layer has far fewer words to score
- It drops the attention layers
- It is trained only on short sentences
E: It judges whether each token was replaced. More training signal per sequence means the same quality with less compute.

Q: How does a BERT-style model answer a question from a passage in extractive QA?
+ It scores each token as a possible start or end
- It generates the answer word by word, after reading the passage
- It classifies the passage as relevant or not
- It retrieves a similar question from its training data
E: The answer is always a span copied from the passage.

Q: A company must route 50 million support emails a month into 30 queues. It has 40,000 labelled examples and a tight budget. What's the best fit?
+ Fine-tune a small encoder such as DeBERTa or ModernBERT
- Send every email to the largest available LLM with a long prompt
- Train a BERT model from scratch on the 40,000 emails
- Use an unsmoothed n-gram language model
E: With plenty of labels and huge volume, a fine-tuned encoder gives strong accuracy at a small fraction of an LLM's cost.

Q: For NER, "playing" is split into "play" and "##ing". What's the usual way to label it during fine-tuning?
+ Put the word's label on its first piece and leave the other pieces out of the loss
- Give both pieces the label O
- Drop words that split into several pieces
- Merge the pieces back into one token before training
E: Hugging Face marks the ignored pieces with the label −100.
:::
