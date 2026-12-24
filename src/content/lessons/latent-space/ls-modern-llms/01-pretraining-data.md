---
id: pretraining-data
title: Pretraining Data
summary: Where a language model's knowledge comes from. Turning a web crawl into training text; heuristic and model-based quality filters; deduplication; mixing domains and languages; how much repeated data is worth; annealing on the best data; and how data choices are tested.
minutes: 26
xp: 120
tags: pretraining, data, filtering, deduplication, data mixture, llm
added: 0.5.0
---

Open models now train on 15 trillion tokens or more, and their architectures differ far less than their data does. Teams that publish their recipes mostly report that better data, not a better block, gave the biggest gains. This lesson follows a document from a web crawl to a training batch.

## From crawl to text

Most pretraining text starts with **Common Crawl**, a non-profit that has crawled the web since 2008. Each crawl holds billions of pages, but only a small share of what they contain is worth training on. A typical pipeline:
1. **Filter URLs** against block lists of adult, spam and malware sites.
2. **Extract the text** from the HTML, dropping menus, adverts and footers. Hugging Face's FineWeb project found that running a good extractor on the raw HTML beat Common Crawl's own pre-extracted text.
3. **Identify the language** with a fast classifier, and keep pages confidently in the languages you want.
4. **Apply heuristic quality filters** (below).
5. **Deduplicate** exact and near-duplicate documents.
6. **Score quality with a model** and keep the best.
7. **Remove personal data** such as email addresses, and filter toxic content.

FineWeb's version of this pipeline produced 15 trillion tokens from 96 crawls. Code (from licensed repositories), maths pages, books, encyclopaedias, papers and other languages come through pipelines of their own.

## Heuristic filters

Simple rules remove a surprising amount of junk. DeepMind's Gopher rules (2021), and similar ones from Google's C4 dataset, drop a document when, for example:
- it has fewer than 50 or more than 100,000 words;
- its mean word length is outside 3–10 characters, which catches lists of numbers and long strings of junk;
- hash symbols and ellipses make up more than a tenth of the words;
- more than 90% of its lines start with a bullet, or more than 30% end with an ellipsis, as navigation pages and teasers do;
- fewer than 80% of its words contain a letter;
- it contains fewer than two common words such as "the", "and" or "of", which real prose almost always does;
- many of its lines or paragraphs are duplicates of each other.

Each rule is crude and removes some good pages, so teams check every rule by training small models with and without it.

## Deduplication

The web repeats itself: mirrors, templates, scraped copies and boilerplate. Duplicates waste compute, make models memorise and regurgitate text, and can leak test sets into training. Exact duplicates are found by hashing normalised text. Near-duplicates are found with MinHash and locality-sensitive hashing, which the data efficiency lesson builds from scratch.

How widely to deduplicate is itself a choice. FineWeb found that removing duplicates *within* each crawl gave better models than removing them across all crawls. Global deduplication removed many good pages that had been crawled repeatedly, and left proportionally more of the low-quality pages that are unique.

## Model-based quality filtering

The biggest recent gains come from classifiers that score each page's quality:
- **Reference-based.** GPT-3 trained a classifier to tell curated text (its WebText collection, Wikipedia and books) from raw Common Crawl pages, and favoured the pages that scored well. LLaMA did something similar, using pages cited as references in Wikipedia as its good examples.
- **Instruction-like text.** The DataComp-LM project (DCLM) trained a fast linear text classifier to tell high-quality instruction data and explanatory forum answers from random web pages, then kept the top 10% of pages.
- **Teacher-labelled.** FineWeb-Edu had a large model rate hundreds of thousands of pages for educational value on a 0–5 scale, trained a small classifier on those ratings, and kept pages scoring 3 or more. That left 1.3 trillion tokens, which gave clearly better results on knowledge and reasoning benchmarks than the full dataset.

Classifiers have their own biases. They can favour one register of English, one set of topics or one kind of writer, so it's worth checking what they throw away as well as what they keep.

## Mixing sources

The final dataset is a **mixture**. Meta's Llama 3 settled on roughly half general knowledge, a quarter maths and reasoning, 17% code and 8% other languages. Mixtures are tuned with small proxy models. RegMix trains hundreds of tiny models on different mixtures and fits a regression that predicts how an untried mixture will perform. DoReMi trains a single small model that shifts weight towards the domains where it lags a reference model most, without looking at any benchmark.

Small sources pose a dilemma. Sampling in proportion to size starves them, so a common compromise samples source $i$ with probability proportional to its size $n_i$ raised to a power $\alpha$ between 0 and 1:

$$p_i = \frac{n_i^{\alpha}}{\sum_j n_j^{\alpha}}$$

With $\alpha = 1$, sampling is proportional to size, and with $\alpha = 0$ every source gets the same share. Multilingual models such as mT5 used $\alpha = 0.3$. Upsampling a small source means repeating it, which raises the next question.

## How much is repeated data worth?

Muennighoff and colleagues (2023) trained hundreds of models on repeated data. With $U$ unique tokens seen for $R$ extra epochs, the data was worth as much as this many unique tokens:

$$D' = U + U R^{*}\left(1 - e^{-R/R^{*}}\right)$$

Here $R^{*} \approx 15.4$ was fitted from their runs. Up to about 4 epochs, repeated data is almost as good as fresh data: 4 epochs of 100 billion tokens are worth about 373 billion fresh ones. Beyond about 16 epochs, extra repetition adds almost nothing, and the most it can ever be worth is about 16 times the unique data. With high-quality text limited, this is why filtering harder and repeating the best data has become a deliberate strategy.

## Annealing and synthetic data

Training usually ends by decaying the learning rate, and this **annealing** phase is when data has its strongest effect. Llama 3 upsampled its highest-quality sources, including maths and code, during the final stage. Meta also used short annealing runs on a trained model to measure whether a small new dataset was worth adding, which is far cheaper than training from scratch.

**Synthetic data** is now part of pretraining too. Microsoft's Phi models were trained largely on generated "textbook-quality" text and exercises, and other teams rephrase web pages into cleaner styles. The risks are those of synthetic data generally: lost diversity, inherited errors and the teacher's biases.

## Testing data choices

Each step in the pipeline is a hypothesis, tested by **ablation**: train identical small models, often a billion or two parameters on tens of billions of tokens, on data with and without the change, and compare them. The benchmarks used must show a clear signal at small scale, so teams favour ones on which small models score above chance. Results at small scale usually, but not always, carry over to large models.

Pretraining data also raises questions beyond quality: copyright and licences, site owners who opt out through `robots.txt` (an increasing share of the web), personal data, and test sets leaking into training, which the benchmarks lesson covers.

:::exercise
id: pretrain-filter
title: A pretraining data pipeline in miniature
--- prompt
Implement these in Python with NumPy.

- `quality_flags(text)`: return the names of the rules a document breaks, in this order:
  - `"length"`: fewer than 50 or more than 100,000 words (words are `text.split()`; if there are none, return just `["length"]`);
  - `"word_length"`: mean word length outside 3–10 characters;
  - `"symbols"`: the number of `#`, `...` and `…` occurrences is more than 0.1 times the number of words;
  - `"bullets"`: more than 90% of the non-empty lines (stripped) start with `-`, `*` or `•`;
  - `"ellipsis_lines"`: more than 30% of the non-empty lines end with `...` or `…`;
  - `"alphabetic"`: fewer than 80% of words contain a letter;
  - `"stop_words"`: fewer than 2 of the words in `STOP_WORDS` appear (lowercase each word and strip `.,;:!?`);
  - `"duplicate_lines"`: more than 30% of the non-empty lines repeat an earlier line.
- `mixture_weights(tokens, alpha)`: sampling probabilities proportional to `tokens ** alpha`.
- `epochs(tokens, weights, budget)`: how many times each source is seen when `budget` tokens are drawn with these weights.
- `effective_tokens(unique, n_epochs, r_star=15.4)`: the lesson's formula with `R = n_epochs − 1`. For `n_epochs` of 1 or less, return `unique * n_epochs`.
- `train_quality(good_docs, bad_docs)` and `quality_score(model, doc)`: a naive Bayes quality classifier. Split documents into words with `words_of`. Estimate each word's probability in each class with add-one smoothing over the combined vocabulary. The score is the log prior ratio (the log of the number of good documents over the number of bad ones), plus, for each word in the document that was seen in training, the log of its probability under the good class minus the log of its probability under the bad class. Ignore unseen words.
--- starter
import math
import re
from collections import Counter

import numpy as np

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}


def words_of(doc):
    return re.findall(r"[a-z']+", doc.lower())


def quality_flags(text):
    words = text.split()
    return [] if len(words) >= 50 else ["length"]


def mixture_weights(tokens, alpha):
    tokens = np.asarray(tokens, dtype=float)
    return tokens / tokens.sum()


def epochs(tokens, weights, budget):
    return np.ones(len(tokens))


def effective_tokens(unique, n_epochs, r_star=15.4):
    return unique * n_epochs


def train_quality(good_docs, bad_docs):
    return set(w for d in good_docs for w in words_of(d))


def quality_score(model, doc):
    return sum(1 if w in model else -1 for w in words_of(doc))
--- solution
import math
import re
from collections import Counter

import numpy as np

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}


def words_of(doc):
    return re.findall(r"[a-z']+", doc.lower())


def quality_flags(text):
    words = text.split()
    if not words:
        return ["length"]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    flags = []
    if not 50 <= len(words) <= 100_000:
        flags.append("length")
    mean_len = sum(len(w) for w in words) / len(words)
    if not 3 <= mean_len <= 10:
        flags.append("word_length")
    symbols = text.count("#") + text.count("...") + text.count("…")
    if symbols > 0.1 * len(words):
        flags.append("symbols")
    if sum(line.startswith(("-", "*", "•")) for line in lines) > 0.9 * len(lines):
        flags.append("bullets")
    if sum(line.endswith(("...", "…")) for line in lines) > 0.3 * len(lines):
        flags.append("ellipsis_lines")
    if sum(any(c.isalpha() for c in w) for w in words) < 0.8 * len(words):
        flags.append("alphabetic")
    if len(STOP_WORDS & {w.lower().strip(".,;:!?") for w in words}) < 2:
        flags.append("stop_words")
    seen, repeats = set(), 0
    for line in lines:
        repeats += line in seen
        seen.add(line)
    if repeats > 0.3 * len(lines):
        flags.append("duplicate_lines")
    return flags


def mixture_weights(tokens, alpha):
    scaled = np.asarray(tokens, dtype=float) ** alpha
    return scaled / scaled.sum()


def epochs(tokens, weights, budget):
    return np.asarray(weights, dtype=float) * budget / np.asarray(tokens, dtype=float)


def effective_tokens(unique, n_epochs, r_star=15.4):
    if n_epochs <= 1:
        return unique * n_epochs
    r = n_epochs - 1
    return unique + unique * r_star * (1 - math.exp(-r / r_star))


def train_quality(good_docs, bad_docs):
    good = Counter(w for d in good_docs for w in words_of(d))
    bad = Counter(w for d in bad_docs for w in words_of(d))
    vocab = set(good) | set(bad)
    n_good, n_bad, v = sum(good.values()), sum(bad.values()), len(vocab)
    weights = {
        w: math.log((good[w] + 1) / (n_good + v)) - math.log((bad[w] + 1) / (n_bad + v))
        for w in vocab
    }
    return math.log(len(good_docs) / len(bad_docs)), weights


def quality_score(model, doc):
    prior, weights = model
    return prior + sum(weights.get(w, 0.0) for w in words_of(doc))
--- tests
import math

import numpy as np

good = ("The river runs through the middle of the old town, and the bridges that cross it were built over many centuries. "
        "Each one tells a story about the people who lived here and the trades that made them rich. In the spring, the water "
        "rises with melting snow from the hills, and boats carry visitors past the markets. Historians have studied the stone "
        "carvings on the oldest bridge and believe that they record floods from long ago.")
assert quality_flags(good) == [], f"Ordinary prose should pass every rule. Got {quality_flags(good)}"
assert quality_flags("Too short to keep.")[0] == "length"
assert quality_flags("") == ["length"]
bullets = "\n".join(f"- point {i} is about the topic and the details" for i in range(10))
assert quality_flags(bullets) == ["bullets"], f"Got {quality_flags(bullets)}"
teasers = "\n".join(f"read more about story number {i} and the rest of the news today..." for i in range(10))
assert quality_flags(teasers) == ["ellipsis_lines"], f"Got {quality_flags(teasers)}"
tags = " ".join(f"#tag{i} the best of photo and art" for i in range(12))
assert quality_flags(tags) == ["symbols"], f"Got {quality_flags(tags)}"
numbers = " ".join(f"{i * 7919 % 1000} {i}.{i}" for i in range(40)) + " the and of the to"
assert quality_flags(numbers) == ["alphabetic"], f"Got {quality_flags(numbers)}"
advert = "Buy cheap shoes online. Great deals daily. Fast shipping worldwide. " * 6
assert quality_flags(advert) == ["stop_words"], f"Got {quality_flags(advert)}"
repeated = "\n".join(["Subscribe to the newsletter and the blog for weekly updates on all of our news"] * 6
                     + [f"Line {i} has a little story about the town and its river" for i in range(6)])
assert quality_flags(repeated) == ["duplicate_lines"], f"Got {quality_flags(repeated)}"

assert np.allclose(mixture_weights([900, 100], 0.5), [0.75, 0.25])
assert np.allclose(mixture_weights([900, 100], 1.0), [0.9, 0.1])
assert np.allclose(mixture_weights([900, 100], 0.0), [0.5, 0.5])
assert np.allclose(epochs([900e9, 100e9], [0.75, 0.25], 1e12), [5 / 6, 2.5]), "The small source is seen 2.5 times"

assert abs(effective_tokens(100e9, 4) / 1e9 - 372.59) < 0.01, f"Four epochs of 100B are worth about 373B. Got {effective_tokens(100e9, 4) / 1e9:.2f}B"
assert effective_tokens(100e9, 1) == 100e9
assert effective_tokens(100e9, 0.5) == 50e9
assert abs(effective_tokens(100e9, 1000) / 100e9 - 16.4) < 0.01, "Endless repetition is worth at most about 16 times the unique data"

model = train_quality(["a a b"], ["b c"])
assert abs(quality_score(model, "a") - math.log(2.5)) < 1e-12, f"P(a | good) = 3/6 and P(a | bad) = 1/5. Got {quality_score(model, 'a'):.4f}"
assert abs(quality_score(model, "c") - math.log((1 / 6) / (2 / 5))) < 1e-12
assert quality_score(model, "z") == 0.0, "Unseen words are ignored"
good_docs = ["the proof shows that the function is continuous", "we measure the energy of the system with care",
             "the theorem follows from the lemma and the definition"]
bad_docs = ["click here to buy cheap pills now", "buy now best price click click", "free money click here now"]
classifier = train_quality(good_docs, bad_docs)
assert quality_score(classifier, "the lemma shows the function is continuous") > 0
assert quality_score(classifier, "click here for cheap money") < 0
long_words = " ".join(["internationalisation"] * 57 + ["the", "and", "of"])
short_words = " ".join(["we", "go"] * 28 + ["the", "and", "of", "to"])
assert quality_flags(long_words) == ["word_length"] and quality_flags(short_words) == ["word_length"], f"Mean word lengths of 19 and 2 are both outside 3-10. Got {quality_flags(long_words)} and {quality_flags(short_words)}"
mostly_fine = "\n".join(["The old mill stands by the river", "- It was built with local stone", "Farmers brought their grain to the miller...",
                         "The wheel turned all day", "The wheel turned all day", "Flour dust covered the floor", "Children played near the weir",
                         "The owner kept careful accounts", "A fire closed the mill in winter", "Visitors come to see it now"])
assert quality_flags(mostly_fine) == [], f"One bullet, one trailing ellipsis and one repeated line in ten are fine. Got {quality_flags(mostly_fine)}"
capitals = " ".join(["The city And its people"] * 12)
assert quality_flags(capitals) == [], f"Lowercase the words before looking for stop words. Got {quality_flags(capitals)}"
assert abs(train_quality(["a"], ["a", "a"])[0] + math.log(2)) < 1e-12, "Half as many good documents as bad ones: a prior of ln 1/2"
assert abs(effective_tokens(1.0, 2) - 1.968224) < 1e-6, "A second epoch adds 15.4 × (1 - e^(-1/15.4)) = 0.968 of the unique data"
assert abs(quality_score(train_quality(["b c"], ["a a b"]), "a") - math.log(0.4)) < 1e-12, "P(a | good) = 1/5 and P(a | bad) = 3/6: count every occurrence of a word"
--- hint
Compute each rule's share against the number of words or non-empty lines, and append the flag names in the order given. For the mixture, `tokens ** alpha` normalised to sum to 1. In the classifier, word `w`'s probability in the good class is `(count + 1) / (total good words + vocabulary size)`; store the difference of the two logs for each word, plus the log prior ratio.
:::

:::quiz
Q: Two sources hold 900 billion and 100 billion tokens. With temperature sampling at α = 0.5, what percentage of training samples come from the small source?
= 25 ~ 0.5
E: √100 / (√900 + √100) = 10 / 40 = 25%, compared with 10% when sampling in proportion to size.

Q: According to Muennighoff and colleagues' fit, about how many epochs of repeated data are nearly as good as fresh data?
+ About 4
- Exactly 1: any repetition is wasted
- About 40
- Any number, as long as the data is high quality
E: Up to about 4 epochs, repeated tokens are worth almost as much as new ones. Beyond about 16, extra repetition adds almost nothing.

Q: What did FineWeb-Edu use to decide which pages to keep?
+ A classifier trained on a large model's ratings
- The number of links pointing to each page from others
- A list of banned words
- Human ratings of every page, from several annotators
E: A large model rated a sample of pages from 0 to 5, a cheap classifier learned to predict the ratings, and pages scoring 3 or more were kept.

Q: Why might deduplicating across all crawls give worse models than deduplicating within each crawl?
+ Good pages are the ones that get removed most
- It is too slow to finish, so some crawls are left out
- Duplicates improve a model's accuracy on rare facts
- It removes every page from the older crawls, good or bad
E: They're crawled many times, so what remains has proportionally more low-quality pages that happen to be unique. FineWeb found that global deduplication left a lower-quality mix than deduplicating each crawl separately.

Q: Why do teams anneal on their best data at the end of pretraining?
+ Data seen while the learning rate decays has an outsized effect on the final model
- The model can't learn anything new earlier in training
- Annealing removes duplicates
- It makes the model's tokeniser more efficient
E: Llama 3 upsampled high-quality maths and code in its final stage, and used short annealing runs to judge whether new datasets were worth adding.

Q: A document consists of 12 lines, and 6 of them are identical copies of one line. What percentage of the lines repeat an earlier line?
= 41.7 ~ 0.5
E: The first copy is new; the other 5 repeat it: 5/12 ≈ 41.7%, above a 30% threshold.

Q: Why must data ablations use benchmarks on which small models score above chance?
+ Otherwise the scores are noise, and show nothing
- Large models ignore benchmarks that small models can't do, so nothing could be compared
- Benchmarks are only valid for small models
- It makes training faster
E: Ablations train small models, so the benchmarks need to show a clear signal at that scale.
:::
