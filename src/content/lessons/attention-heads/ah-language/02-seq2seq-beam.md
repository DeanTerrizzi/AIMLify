---
id: seq2seq-beam
title: Sequence-to-Sequence Models and Beam Search
summary: Encoder-decoder models for translation, summarisation and speech. The bottleneck that attention fixed, teacher forcing and exposure bias, why decoding is a search problem, beam search with length normalisation and its curious failures, and how translation is scored with BLEU, chrF and learned metrics.
minutes: 28
xp: 95
tags: seq2seq, encoder-decoder, beam-search, translation, bleu, decoding
added: 0.5.0
---

Many language tasks turn one sequence into another of a different length: French into English, a long article into a summary, audio into a transcript, a question into SQL. **Sequence-to-sequence** (seq2seq) models were built for exactly this. They launched neural machine translation in 2014, introduced attention to the world, and still run inside translation and speech systems today.

## The encoder-decoder idea

A seq2seq model has two parts:

- The **encoder** reads the input $x$ and turns it into internal representations.
- The **decoder** writes the output one token at a time, each choice depending on the input and on the tokens written so far.

The model defines the probability of an output as a product of next-token probabilities:

$$P(y \mid x) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, x)$$

The output ends when the decoder emits a special end token, so its length is decided along the way.

### The bottleneck, and attention

The first neural translators (2014) used recurrent networks. The encoder read the whole source sentence and passed only its *final hidden state* to the decoder. Every detail of a 40-word sentence had to squeeze into one vector of a few hundred numbers, and quality fell sharply on long sentences. (One early trick was to feed the source in reverse, so the first words were the freshest in memory.)

**Attention** removed the bottleneck. At every decoding step, the decoder compares its current state with *all* the encoder's states and takes a weighted average of them, focusing on the source words that matter for the next output word. Long sentences stopped being a problem, and the attention weights even showed rough word alignments between the two languages.

The transformer (2017) kept this structure and replaced recurrence with attention everywhere. Its decoder has self-attention over the output so far, plus **cross-attention**, in which queries come from the decoder and keys and values from the encoder's output.

## Training: teacher forcing

Training maximises the log-probability of the reference output. At each position, the decoder is fed the *true* previous tokens, not its own guesses, and is scored with cross-entropy on the next one. This is **teacher forcing**. In a transformer, all positions are trained in parallel, with a causal mask so that each one only sees the past.

Teacher forcing creates a mismatch called **exposure bias**. In training, the model only ever sees correct prefixes. At inference, it reads its own output, and one early mistake can lead it into situations it never practised. Fixes include *scheduled sampling* (sometimes feeding the model its own predictions during training) and training on whole-sequence scores. In practice, large models trained on plenty of data, combined with good decoding, have mostly made exposure bias a secondary concern.

## Decoding is a search problem

Once trained, we want the most probable output:

$$\hat{y} = \arg\max_y P(y \mid x)$$

There are $V^T$ possible outputs of length $T$ for a vocabulary of $V$ tokens, far too many to check. So we search.

**Greedy decoding** takes the single most likely token at each step. It is fast, but it can't take back a choice. A token that looks best now can lead to continuations that are all poor, while a slightly less likely first token opens up a much better sentence.

**Beam search** keeps several options open:

1. Start with one empty hypothesis.
2. At each step, extend every hypothesis in the beam by every possible next token, scoring each candidate by its total log-probability.
3. Keep the $b$ best candidates, where $b$ is the **beam width**.
4. A candidate that ends with the end token is finished and set aside. In the simplest version it gives up its place, so the beam shrinks.
5. Stop when $b$ hypotheses have finished, or at a length limit, and return the best finished one.

Each step scores $b \times V$ candidates, so the cost grows linearly with the beam width. Width 1 is greedy decoding.

:::widget beam-search
:::

### Length bias and the empty translation

Every token multiplies in a probability below 1, so every token makes the log-probability more negative. Raw scores therefore favour **short outputs**. The effect can be extreme. In one study of a standard translation model, an exact search found that the single most likely output was the *empty translation* for more than half of the test sentences. Narrow beams rarely found it, and their search errors happened to hide the model's flaw.

This explains a long-observed puzzle, the "beam search curse": widening the beam often makes translations *worse* and shorter, because a wider beam is better at finding these short, high-scoring outputs.

The standard fix is **length normalisation**. Rank finished hypotheses by their log-probability divided by a power of their length:

$$\text{score}(y) = \frac{\log P(y \mid x)}{|y|^{\alpha}}$$

With $\alpha = 0$ there is no correction, and with $\alpha = 1$ the score is the average log-probability per token. Systems typically use $\alpha$ between 0.6 and 1, tuned on a validation set. Google's 2016 translation system used a smoother variant, $((5 + |y|)/6)^{\alpha}$, plus a *coverage penalty* that rewards translations attending to every source word.

### Beam search in practice

- **Width.** Translation and speech systems use beams of about 4 to 10. Larger beams cost more and rarely help.
- **N-best lists.** The finished hypotheses form a ranked list, which a stronger model can rerank.
- **Diversity.** Beam hypotheses often differ by a single word. *Diverse beam search* splits the beam into groups and penalises groups for repeating each other.
- **Open-ended generation.** For stories and chat, the most probable text is bland and repetitive, and many different answers are good. There, chat assistants sample instead (see the decoding and sampling lesson). Beam search suits tasks with one right answer: translation, transcription and structured outputs.

## Measuring output quality

Grading generated text automatically is hard, because a sentence can be right in many ways.

**BLEU**, the long-time translation metric, compares the output with one or more reference translations:

- For $n = 1$ to 4, it computes the fraction of the output's n-grams that also appear in a reference, with each reference n-gram counted at most as many times as it appears there.
- It takes the geometric mean of these four precisions.
- It multiplies by a **brevity penalty**, $\text{BP} = \min(1, e^{1 - r/c})$, where $c$ is the output length and $r$ the reference length, because precision alone would reward short outputs.

BLEU correlates with human judgement over a whole test set, but poorly on single sentences. It ignores synonyms, and it depends on tokenisation, so scores are only comparable when computed with the same tool, such as sacreBLEU.

Other metrics fill the gaps:

- **chrF** compares character n-grams. It is kinder to word endings and works better for morphologically rich languages.
- **ROUGE** measures n-gram recall against reference summaries.
- **Learned metrics** such as COMET and BLEURT are neural models trained to predict human quality ratings. They agree with people much better than BLEU, and are now the main metric in translation research.
- **Human evaluation** is still the final word for important decisions.

## Seq2seq today

- **T5** framed every task as text-to-text ("translate English to German: …", "summarize: …") with one encoder-decoder model. **BART** pretrained an encoder-decoder by reconstructing corrupted text.
- **NLLB-200** translates between 200 languages, including many with little training data.
- **Whisper** is an encoder-decoder from audio to text (see the speech lesson).
- **Decoder-only LLMs** do the same jobs by placing the input in the prompt. Encoder-decoders still have an efficiency edge when inputs are long and outputs short: the encoder reads the input once, and every decoding step reuses its output through cross-attention.

:::exercise
id: s2s-beam-search
title: Beam search with length normalisation
--- prompt
Write `beam_search(next_probs, b, max_len, alpha=0.0)`.

- `next_probs(prefix)` takes a tuple of tokens and returns a dict mapping each possible next token to its probability. The end token is `"</s>"`.
- Start from the empty prefix with log-probability 0.
- At each step, extend every live hypothesis by every token in its `next_probs`, adding the log of the probability. Keep the best candidates by total log-probability. How many you keep is `b` minus the number of hypotheses already finished.
- A kept candidate ending in `"</s>"` is finished. Stop when `b` hypotheses have finished, when none are live, or after `max_len` steps. Discard any that never finished.
- Return `(tokens, score)` for the finished hypothesis with the highest score, `log P / len(tokens) ** alpha`. Here `tokens` is a tuple that includes the final `"</s>"`, and its length counts it.

The starter does greedy decoding.
--- starter
import math

EOS = "</s>"


def beam_search(next_probs, b, max_len, alpha=0.0):
    tokens, logp = (), 0.0
    for _ in range(max_len):
        probs = next_probs(tokens)
        token = max(probs, key=probs.get)
        tokens, logp = tokens + (token,), logp + math.log(probs[token])
        if token == EOS:
            break
    return tokens, logp / len(tokens) ** alpha
--- solution
import math

EOS = "</s>"


def beam_search(next_probs, b, max_len, alpha=0.0):
    live = [((), 0.0)]
    finished = []
    for _ in range(max_len):
        slots = b - len(finished)
        if slots <= 0 or not live:
            break
        candidates = []
        for tokens, logp in live:
            for token, p in next_probs(tokens).items():
                if p > 0:
                    candidates.append((tokens + (token,), logp + math.log(p)))
        candidates.sort(key=lambda c: c[1], reverse=True)
        live = []
        for tokens, logp in candidates[:slots]:
            (finished if tokens[-1] == EOS else live).append((tokens, logp))
    tokens, logp = max(finished, key=lambda h: h[1] / len(h[0]) ** alpha)
    return tokens, logp / len(tokens) ** alpha
--- tests
import math

T = {
    "": {"the": 0.55, "a": 0.2, "</s>": 0.13, "black": 0.12},
    "the": {"cat": 0.42, "black": 0.4, "dark": 0.1, "</s>": 0.08},
    "the cat": {"sleeps": 0.4, "is": 0.3, "black": 0.25, "</s>": 0.05},
    "the cat sleeps": {"</s>": 0.95, "soundly": 0.05},
    "the cat sleeps soundly": {"</s>": 1.0},
    "the cat is": {"sleeping": 0.9, "black": 0.1},
    "the cat is sleeping": {"</s>": 1.0},
    "the cat is black": {"</s>": 1.0},
    "the cat black": {"sleeps": 0.7, "</s>": 0.3},
    "the cat black sleeps": {"</s>": 1.0},
    "the black": {"cat": 0.92, "</s>": 0.04, "sleeps": 0.04},
    "the black sleeps": {"</s>": 1.0},
    "the black cat": {"sleeps": 0.57, "is": 0.36, "</s>": 0.07},
    "the black cat sleeps": {"</s>": 0.95, "soundly": 0.05},
    "the black cat sleeps soundly": {"</s>": 1.0},
    "the black cat is": {"sleeping": 0.9, "</s>": 0.1},
    "the black cat is sleeping": {"</s>": 0.95, "soundly": 0.05},
    "the black cat is sleeping soundly": {"</s>": 1.0},
    "the dark": {"cat": 0.9, "</s>": 0.1},
    "the dark cat": {"sleeps": 0.8, "</s>": 0.2},
    "the dark cat sleeps": {"</s>": 1.0},
    "a": {"black": 0.7, "cat": 0.25, "</s>": 0.05},
    "a black": {"cat": 0.92, "</s>": 0.08},
    "a black cat": {"sleeps": 0.62, "is": 0.3, "</s>": 0.08},
    "a black cat sleeps": {"</s>": 1.0},
    "a black cat is": {"sleeping": 1.0},
    "a black cat is sleeping": {"</s>": 1.0},
    "a cat": {"sleeps": 0.7, "</s>": 0.3},
    "a cat sleeps": {"</s>": 1.0},
    "black": {"cat": 0.8, "</s>": 0.2},
    "black cat": {"sleeps": 0.75, "</s>": 0.25},
    "black cat sleeps": {"</s>": 1.0},
}


def model(prefix):
    return T[" ".join(prefix)]


def words(tokens):
    return " ".join(t for t in tokens if t != "</s>")


tokens, score = beam_search(model, 1, 8)
assert words(tokens) == "the cat sleeps", f"Width 1 is greedy decoding; got {words(tokens)!r}"
assert list(tokens)[-1] == "</s>", "Return the tokens including the final '</s>'"
tokens, score = beam_search(model, 2, 8)
assert words(tokens) == "the black cat sleeps", f"A beam of 2 should find 'the black cat sleeps'; got {words(tokens)!r}"
best = math.log(0.55 * 0.4 * 0.92 * 0.57 * 0.95)
assert abs(score - best) < 1e-9, "With alpha = 0 the score is the total log-probability"
tokens, score = beam_search(model, 3, 8)
assert list(tokens) == ["</s>"], f"With b = 3 and no length penalty the empty translation wins; got {words(tokens)!r}"
tokens, score = beam_search(model, 3, 8, alpha=1.0)
assert words(tokens) == "the black cat sleeps", f"Length normalisation should rescue b = 3; got {words(tokens)!r}"
assert abs(score - best / 5) < 1e-9, "Divide by the length, counting '</s>'"
tokens, _ = beam_search(model, 5, 8, alpha=1.5)
assert words(tokens) == "the black cat is sleeping", f"A strong length bonus favours the longer phrasing; got {words(tokens)!r}"
P = {"": {"</s>": 0.5, "a": 0.4, "b": 0.1}, "a": {"x": 0.6, "y": 0.4}, "a x": {"</s>": 0.5, "z": 0.5}, "a y": {"</s>": 1.0}}
tokens, _ = beam_search(lambda prefix: P[" ".join(prefix)], 2, 5, alpha=1.0)
assert list(tokens) == ["</s>"], f"Once one hypothesis has finished, a beam of 2 has one place left, so 'a y' is dropped; got {words(tokens)!r}"
--- hint
Keep two lists of `(tokens, logp)` pairs: `live` and `finished`. Each step, build every candidate from the live list, sort by log-probability (highest first), and walk through the first `b - len(finished)` of them, putting each into `finished` or the new `live` list depending on its last token.
:::

:::quiz
Q: Why did early recurrent encoder-decoders translate long sentences badly?
+ One fixed-size vector had to hold everything
- They couldn't output the end token at the right place
- Their vocabularies were too small for long sentences
- They were trained on short sentences without teacher forcing
E: Attention fixed this by letting the decoder look back at every encoder state.

Q: What is exposure bias?
+ At inference the model reads its own outputs, mistakes included
- The model is shown too few training examples, so it can't learn what a good output is
- Beam search prefers short outputs
- Attention weights concentrate on the first source word
E: In training the decoder always sees correct previous tokens. Teacher forcing never lets the model practise recovering from its own mistakes.

Q: A beam of width 4 runs over a vocabulary of 32,000 tokens. How many candidates are scored at each step before pruning?
= 128000
E: Each of the 4 hypotheses is extended by every token: 4 × 32,000.

Q: Two finished hypotheses: A has log P = −2.0 with 4 tokens, and B has log P = −2.4 with 6 tokens. With a length penalty of α = 1, what is B's score?
= -0.4 ~ 0.001
E: A scores −2.0 / 4 = −0.5, so B wins once length is taken into account, although A wins on raw probability.

Q: An 18-word translation is scored against a 20-word reference. What is BLEU's brevity penalty?
= 0.895 ~ 1%
E: BP = exp(1 − 20/18) = exp(−0.111) ≈ 0.895.

Q: Why do chat assistants usually sample rather than use beam search?
+ The most probable text tends to be bland
- Beam search can't be run on GPUs
- Sampling always finds the most likely answer
- Beam search only works for translation between European languages
E: In open-ended writing, many different answers are good. Beam search suits tasks with one right answer, such as translation and transcription.
:::
