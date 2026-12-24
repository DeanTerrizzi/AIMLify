---
id: data-efficiency-green
title: Data Efficiency and Green AI
summary: Spending less compute by training on better data, and measuring what the compute costs the planet. Deduplication with MinHash and locality-sensitive hashing, pruning datasets, quality filtering, how much repeating data costs, then energy, carbon, water and hardware, and how to measure and reduce them.
minutes: 24
xp: 110
tags: data efficiency, deduplication, minhash, energy, carbon, sustainability
added: 0.5.0
---

Every previous lesson in this module made the *model* cheaper. This one looks at the other two levers. The first is the data: training on fewer, better examples can reach the same quality with a fraction of the compute. The second is the cost that compute has outside the data centre, in energy, carbon and water. Engineers who can measure that cost, and cut it, are increasingly in demand.

## Duplicates waste compute

Web-scale datasets are full of repeats: mirrored pages, boilerplate, licences, templated product listings, and the same news story syndicated a thousand times. Duplicates cost more than the compute spent on them:
- **Memorisation.** Text seen many times is far more likely to be reproduced word for word, including private data.
- **Contamination.** Copies of benchmark questions inflate evaluation scores.
- **Skew.** Whatever is repeated gets more weight in training than it deserves.

Lee and colleagues (2022) deduplicated common pre-training sets, finding single sentences repeated tens of thousands of times. Models trained on the cleaned data reproduced memorised text about ten times less often, and reached the same accuracy in fewer steps.

**Exact duplicates** are easy: hash each document (or each line, or each paragraph) and keep one copy per hash. **Near-duplicates**, the same page with a different date or a few edited words, need a similarity measure. The usual one compares the sets of **shingles**, the overlapping runs of $n$ words, in two documents with the **Jaccard similarity**:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

Comparing every pair of $N$ documents takes $N^2/2$ comparisons, which is impossible for billions of documents. Two tricks make it feasible.

### MinHash

Apply a random hash function $h$ to every shingle in a set and keep only the smallest value. For two sets, the smallest hash over their union lands on a shingle they share with probability exactly equal to their Jaccard similarity, because every shingle in the union is equally likely to be the minimum:

$$P\big[\min h(A) = \min h(B)\big] = J(A, B)$$

So compute a **signature** of, say, 128 minimums with 128 different hash functions. The share of positions where two signatures agree estimates their similarity, with a standard error of $\sqrt{J(1 - J)/k}$ for $k$ hashes. Each document is reduced to a short, fixed-size signature, however long it is.

### Locality-sensitive hashing

Signatures make each comparison cheap, but there are still $N^2/2$ pairs. **Locality-sensitive hashing** (LSH) avoids comparing most of them. Split each signature into $b$ **bands** of $r$ values, and put each band into a hash table. Two documents become **candidates** if any band matches exactly. The probability of that is:

$$P(\text{candidate}) = 1 - \left(1 - J^{r}\right)^{b}$$

As a function of $J$, this is an S-shaped curve that rises steeply around a threshold:

$$J^* \approx (1/b)^{1/r}$$

With 20 bands of 5, the threshold is about 0.55, close to where the curve is steepest: pairs at 0.75 or more are caught over 99% of the time, and pairs at 0.3 or less under 5% of the time. More rows per band sharpen the threshold and raise it; more bands lower it. Only the candidates are checked properly. MinHash with LSH is the standard near-deduplication step in LLM data pipelines.

**Semantic deduplication** goes further and removes examples that *mean* the same thing in different words. It embeds every example, clusters the embeddings, and drops examples within each cluster that are too close to one another. SemDeDup removed about half of a large image–text dataset this way, with almost no loss in the trained model's quality and half the training time.

## Keep the examples that teach

Once the duplicates are gone, not all the remaining examples are equally useful.

**Quality filtering** removes text that is unlikely to help: pages that are mostly navigation, lists of keywords, machine-generated spam. Pipelines combine simple heuristics (length, the share of symbols, repeated lines) with model-based filters. Some keep pages that a small language model trained on good text finds predictable; others use a classifier trained to recognise text like a trusted reference set. FineWeb-Edu, for example, used a language model to score pages for educational value, trained a cheap classifier on those scores, and kept the top-scoring pages. Models trained on the filtered set learned faster on knowledge and reasoning benchmarks than models trained on the full set.

**Data pruning** ranks the examples in a labelled dataset by how informative they are. Common scores measure how hard an example is for a model trained briefly: how far its predictions are from its label, or how often it is learned and then forgotten during training. Sorscher and colleagues (2022) showed in theory and in practice that a good pruning metric can beat the usual power law, with error falling much faster as data grows. They also showed that the right strategy depends on how much data you have. With little data, keep the *easy* examples, which teach the basic pattern. With lots, keep the *hard* ones, because the easy ones are already learned.

Other ways to need less data:
- **Transfer learning.** Fine-tuning a pre-trained model is the biggest data saving of all. It reuses everything the model already knows.
- **Active learning.** Pay for labels only on the examples the model is least sure about.
- **Self-training and semi-supervised learning.** Use the model's own confident predictions on unlabelled data.
- **Synthetic data.** Generate examples with a stronger model, with care, as the synthetic data lesson covers.

## How much does repeating data cost?

Large language models are now limited by the amount of good text, not just by compute. Compute-optimal training uses roughly 20 tokens per parameter. When unique data runs out, you can repeat it. Muennighoff and colleagues (2023) measured the cost: up to about four passes over the same data, the loss is almost as good as with fresh data. After that, each extra pass helps less, and well beyond that it barely helps at all. Mixing in code, and filtering less strictly, stretches the supply further.

## What compute costs the planet

### Energy and carbon

Start with the energy the hardware uses: its average power multiplied by the running time, summed over every device. The data centre adds overhead for cooling, power conversion and networking, measured by its **power usage effectiveness** (PUE): total facility energy divided by IT energy. The best large data centres run at about 1.1; the industry average is around 1.5.

The carbon emitted depends on how the electricity was generated, measured by the grid's **carbon intensity** in grams of CO₂-equivalent per kilowatt-hour. It ranges from a few tens on grids dominated by hydro, nuclear or wind to around 700 or more on coal-heavy ones; the world average is a little under 500.

$$\text{CO}_2\text{e} = E_{\text{IT}} \times \text{PUE} \times I_{\text{grid}}$$

For example, 512 GPUs averaging 700 W for 30 days use about 258,000 kWh. With a PUE of 1.1 that's about 284,000 kWh at the meter. On a grid at 400 g/kWh, that's about 114 tonnes of CO₂e. On a grid at 50 g/kWh, it's about 14. The same job can differ eightfold, or more, just by where it runs.

### Beyond the electricity bill

- **Embodied carbon.** Manufacturing chips, servers and buildings emits carbon too, spread over the hardware's lifetime. For BLOOM, a 176-billion-parameter model trained on France's low-carbon grid, the estimate for training was about 25 tonnes from electricity, and about twice that once manufacturing and idle hardware were included.
- **Inference.** A popular model is trained once but used billions of times. Google reported that machine learning was 10–15% of its energy use over three years, of which about three-fifths was inference.
- **Water.** Many data centres cool by evaporating water, and power stations use water too. Water use is reported per unit of energy.
- **Rebound.** When something becomes cheaper, people use more of it. Efficiency gains can be swallowed by growth in use, so efficiency alone doesn't guarantee lower totals.

### Measuring and reducing

- **Measure, don't guess.** GPUs report their power draw through NVIDIA's management library, NVML. Tools such as CodeCarbon and Zeus combine readings like these with the grid's intensity. Early estimates of AI's carbon footprint were sometimes far off, in both directions, because they assumed the wrong hardware or the wrong grid. Always state your assumptions.
- **Report efficiency.** The Green AI argument (Schwartz and colleagues, 2020) is that papers should report the compute or energy behind a result, not just its accuracy, so that efficiency is valued.
- **The four levers.** Patterson and colleagues summarised the levers as the **model** (sparse and efficient architectures), the **machine** (accelerators built for ML), the **mechanisation** (efficient data centres with low PUE) and the **map** (where the job runs). Together, they estimated, these can cut emissions by up to a thousand times.
- **Carbon-aware scheduling.** Run flexible jobs, such as batch inference, evaluation sweeps and checkpoint conversions, when and where the grid is cleanest.
- **Don't waste runs.** Debug at small scale, use scaling laws to predict results instead of brute-force searching, reuse pre-trained models, and stop runs that are clearly failing.

:::exercise
id: dedup-carbon
title: Near-duplicate detection and a carbon estimate
--- prompt
Implement near-duplicate detection with MinHash and LSH, and a carbon estimate. Use the provided `h(seed, token)` as your family of hash functions.

- `shingles(text, n)`: the set of overlapping word `n`-grams in the lower-cased text, each joined with single spaces.
- `jaccard(a, b)`: the Jaccard similarity of two non-empty sets.
- `minhash_signature(items, seeds)`: a list with, for each seed, the smallest `h(seed, item)` over the items.
- `estimate_jaccard(sig_a, sig_b)`: the share of positions where two signatures agree.
- `candidate_probability(j, bands, rows)`: the probability that two documents with similarity `j` share at least one band.
- `lsh_candidates(signatures, bands, rows)`: split each signature into `bands` consecutive bands of `rows` values, and return the set of pairs `(i, k)`, with `i < k`, of documents that match exactly in at least one band.
- `co2e_kg(gpus, watts, hours, pue, grid_g_per_kwh)`: the emissions in kilograms of CO₂e.
--- starter
import hashlib


def h(seed, token):
    """A deterministic 64-bit hash of a token, different for each seed."""
    return int.from_bytes(hashlib.blake2b(f"{seed}:{token}".encode(), digest_size=8).digest(), "big")


def shingles(text, n):
    return set(text.split())


def jaccard(a, b):
    return len(a & b) / len(a)


def minhash_signature(items, seeds):
    return [min(h(0, item) for item in items)]


def estimate_jaccard(sig_a, sig_b):
    return 0.5


def candidate_probability(j, bands, rows):
    return j


def lsh_candidates(signatures, bands, rows):
    return set()


def co2e_kg(gpus, watts, hours, pue, grid_g_per_kwh):
    return gpus * watts * hours / 1000
--- solution
import hashlib


def h(seed, token):
    """A deterministic 64-bit hash of a token, different for each seed."""
    return int.from_bytes(hashlib.blake2b(f"{seed}:{token}".encode(), digest_size=8).digest(), "big")


def shingles(text, n):
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b)


def minhash_signature(items, seeds):
    return [min(h(seed, item) for item in items) for seed in seeds]


def estimate_jaccard(sig_a, sig_b):
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def candidate_probability(j, bands, rows):
    return 1 - (1 - j ** rows) ** bands


def lsh_candidates(signatures, bands, rows):
    pairs = set()
    for band in range(bands):
        buckets = {}
        for doc, sig in enumerate(signatures):
            key = tuple(sig[band * rows:(band + 1) * rows])
            buckets.setdefault(key, []).append(doc)
        for docs in buckets.values():
            for x in range(len(docs)):
                for y in range(x + 1, len(docs)):
                    pairs.add((docs[x], docs[y]))
    return pairs


def co2e_kg(gpus, watts, hours, pue, grid_g_per_kwh):
    kwh = gpus * watts / 1000 * hours * pue
    return kwh * grid_g_per_kwh / 1000
--- tests
s = shingles("The cat sat on the mat", 2)
assert s == {"the cat", "cat sat", "sat on", "on the", "the mat"}, f"Expected five lower-cased word pairs. Got {s}"
assert shingles("a b c", 3) == {"a b c"} and shingles("a b", 3) == set()

assert abs(jaccard({1, 2, 3}, {2, 3, 4}) - 0.5) < 1e-12, "Two shared out of four in the union"

A = {f"w{i}" for i in range(0, 80)}
B = {f"w{i}" for i in range(20, 100)}
C = {f"w{i}" for i in range(0, 90)}
seeds = range(200)
sa, sb, sc = (minhash_signature(x, seeds) for x in (A, B, C))
assert len(sa) == 200, f"One minimum per seed. Got {len(sa)} values"
assert sa == minhash_signature(set(A), seeds), "The signature depends only on the set"
for x, y, sx, sy in [(A, B, sa, sb), (A, C, sa, sc), (B, C, sb, sc)]:
    true, est = jaccard(x, y), estimate_jaccard(sx, sy)
    assert abs(est - true) < 0.12, f"The estimate {est:.2f} should be close to the true similarity {true:.2f}"

p = candidate_probability(0.5, 20, 5)
assert abs(p - (1 - (1 - 0.5 ** 5) ** 20)) < 1e-12 and abs(p - 0.4701) < 1e-3, f"Got {p}"
assert candidate_probability(0.9, 20, 5) > 0.99 and candidate_probability(0.2, 20, 5) < 0.01, "The S-curve should be steep"

base = " ".join(f"word{i}" for i in range(120))
near = base.replace("word57", "changed").replace("word90", "edited")
other = " ".join(f"other{i}" for i in range(120))
docs = [base, near, other, base]
sigs = [minhash_signature(shingles(d, 3), range(128)) for d in docs]
pairs = lsh_candidates(sigs, 32, 4)
assert pairs == {(0, 1), (0, 3), (1, 3)}, f"Documents 0 and 3 are identical and 1 is a near copy; 2 is unrelated. Got {sorted(pairs)}"

kg = co2e_kg(512, 700, 720, 1.1, 400)
assert abs(kg - 113_541.12) < 1, f"512 GPUs × 0.7 kW × 720 h × 1.1 × 0.4 kg/kWh ≈ 113,541 kg. Got {kg:,.0f}"
assert abs(co2e_kg(512, 700, 720, 1.1, 50) * 8 - kg) < 1e-6, "A grid eight times cleaner emits eight times less"
assert minhash_signature({"x", "y", "z"}, [3, 4]) == [min(h(s, w) for w in "xyz") for s in (3, 4)], "Take the smallest hash for each seed"
got = lsh_candidates([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4], [1, 9, 3, 9]], 2, 2)
assert got == {(0, 1), (0, 2)}, f"With 2 bands of 2 values, documents 0 and 1 share the first band and 0 and 2 the second. Got {sorted(got)}"
--- hint
Shingles: split the lower-cased text into words and join each window of `n` with spaces. For the signature, loop over the seeds and take `min(h(seed, item) for item in items)`. For LSH, for each band build a dictionary from the band's values (as a tuple) to the documents that have them, then add every pair within a bucket. Energy in kWh is GPUs × kW × hours × PUE, and the grid intensity is in grams per kWh.
:::

:::quiz
Q: Why does the MinHash of two sets agree with probability equal to their Jaccard similarity?
+ The minimum over their union is equally likely to be any element of the union, and the two minimums agree exactly when it is a shared element
- Because hash functions are linear
- Because the hash values are sorted
- It only holds approximately for large sets
E: Under a random hash, every element of A ∪ B is equally likely to have the smallest value. Both sets have that same minimum exactly when the element is in A ∩ B, which happens with probability |A ∩ B| / |A ∪ B|.

Q: With LSH using 20 bands of 5 rows, what is the probability, as a percentage, that two documents with Jaccard similarity 0.8 become candidates?
= 99.96 ~ 0.05
E: 1 − (1 − 0.8⁵)²⁰ = 1 − (1 − 0.32768)²⁰ ≈ 0.9996.

Q: You keep the total signature length fixed but use more rows per band (and so fewer bands). What happens to the similarity threshold?
+ It rises: only more similar pairs become candidates
- It falls: more pairs become candidates
- It stays the same
- The threshold no longer depends on the bands
E: The threshold is about (1/b)^(1/r). A larger r and smaller b push it up.

Q: According to Sorscher and colleagues, which examples should you keep when pruning a dataset that is small?
+ The easy ones, which teach the basic pattern
- The hardest ones
- A random half
- Only the mislabelled ones
E: With little data, the model still needs the core pattern, so easy examples help most. With plenty of data, the easy cases are already learned, and hard examples add more.

Q: 100 GPUs average 500 W for 10 days in a data centre with a PUE of 1.2, on a grid at 300 g CO₂e per kWh. How many tonnes of CO₂e is that?
= 4.32 ~ 0.02
E: 100 × 0.5 kW × 240 h = 12,000 kWh; × 1.2 = 14,400 kWh; × 0.3 kg/kWh = 4,320 kg.

Q: A data centre has a PUE of 1.5. What does that mean?
+ For every kWh used by the computing equipment, another 0.5 kWh goes on cooling, power conversion and other overhead
- It is 1.5 times more efficient than average
- 1.5 kg of CO₂ is emitted per kWh
- The equipment runs at 150% of its rated power
E: PUE is total facility energy divided by the energy delivered to the IT equipment. 1.0 would mean no overhead at all.

Q: Up to about how many passes over the same data did Muennighoff and colleagues find almost as good as fresh data for language models?
= 4 ~ 0
E: Up to about four epochs, repeated data was nearly as valuable as new data. Beyond that, the returns fell quickly.
:::
