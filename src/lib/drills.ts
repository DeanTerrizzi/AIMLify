/**
 * Procedural question generators for the interview drills:
 *  - the Metrics & Probability Gauntlet (exact answers, typed as numbers or expressions),
 *  - the Tensor Shape Sprint (output shapes of common PyTorch operations),
 *  - the Napkin Math Sprint (back-of-the-envelope estimates for models, GPUs and data).
 * Every question is generated together with its answer, so the supply is endless.
 */
import { Random } from './random';

/* ================================ Gauntlet ================================= */

export interface GauntletQuestion {
  text: string;
  answer: number;
  /** Exact answer as shown to the learner, e.g. "5/36" or "ln 4 ≈ 1.386". */
  display: string;
  explanation: string;
  level: 1 | 2 | 3;
}

function gcd(a: number, b: number): number {
  a = Math.abs(a);
  b = Math.abs(b);
  while (b) [a, b] = [b, a % b];
  return a || 1;
}

/** Reduced fraction string: frac(6, 36) -> "1/6"; whole numbers print without a denominator. */
export function frac(num: number, den: number): string {
  const g = gcd(num, den);
  const n = num / g;
  const d = den / g;
  return d === 1 ? String(n) : `${n}/${d}`;
}

function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

/** Round for display, trimming trailing zeros: dec(0.4012, 3) -> "0.401". */
function dec(x: number, digits = 3): string {
  return String(parseFloat(x.toFixed(digits)));
}

/** A random confusion matrix with small, friendly counts. */
function confusion(r: Random) {
  const tp = r.int(2, 9) * 5;
  const fp = r.int(1, 6) * 5;
  const fn = r.int(1, 6) * 5;
  const tn = r.int(4, 14) * 5;
  return { tp, fp, fn, tn, text: `TP = ${tp}, FP = ${fp}, FN = ${fn}, TN = ${tn}` };
}

type Gen = (r: Random) => Omit<GauntletQuestion, 'level'>;

const GAUNTLET_1: Gen[] = [
  (r) => {
    const c = confusion(r);
    const which = r.choice(['precision', 'recall', 'accuracy'] as const);
    const [num, den, why] =
      which === 'precision'
        ? [c.tp, c.tp + c.fp, `TP / (TP + FP) = ${c.tp}/${c.tp + c.fp}.`]
        : which === 'recall'
          ? [c.tp, c.tp + c.fn, `TP / (TP + FN) = ${c.tp}/${c.tp + c.fn}.`]
          : [c.tp + c.tn, c.tp + c.fp + c.fn + c.tn, `(TP + TN) / total = ${c.tp + c.tn}/${c.tp + c.fp + c.fn + c.tn}.`];
    return { text: `A spam filter's results: ${c.text}. What is its ${which}?`, answer: num / den, display: frac(num, den), explanation: why };
  },
  (r) => {
    const neg = r.choice([80, 90, 95, 98, 99]);
    return {
      text: `${neg}% of transactions are legitimate. What accuracy does a "model" that always predicts "legitimate" score?`,
      answer: neg / 100,
      display: `${neg / 100}`,
      explanation: `It is right on every legitimate transaction (${neg}%) and wrong on every fraud. High accuracy, zero recall: why accuracy misleads on imbalanced data.`,
    };
  },
  (r) => {
    const k = r.int(2, 9);
    return {
      text: `A logistic-regression model outputs the logit z = ln ${k}. What probability does the sigmoid give?`,
      answer: k / (k + 1),
      display: frac(k, k + 1),
      explanation: `σ(z) = 1/(1 + e^(−z)) = 1/(1 + 1/${k}) = ${k}/${k + 1}. The logit is the log-odds, so odds ${k}:1.`,
    };
  },
  (r) => {
    const k = r.choice([2, 4, 8, 10, 16]);
    return {
      text: `Your classifier gives the correct class probability 1/${k}. What is the cross-entropy loss (natural log)?`,
      answer: Math.log(k),
      display: `ln ${k} ≈ ${dec(Math.log(k))}`,
      explanation: `Cross-entropy is −ln p(correct class) = −ln(1/${k}) = ln ${k}.`,
    };
  },
  (r) => {
    const rel = r.int(2, 6);
    const total = rel + r.int(1, 6);
    const k = r.choice([5, 10]);
    const found = r.int(1, Math.min(rel, k));
    const which = r.choice(['precision', 'recall'] as const);
    const [num, den] = which === 'precision' ? [found, k] : [found, rel];
    return {
      text: `A search returns its top ${k} documents. ${found} of them are relevant, and the collection holds ${rel} relevant documents in total (of ${total + k} indexed). What is ${which}@${k}?`,
      answer: num / den,
      display: frac(num, den),
      explanation: which === 'precision' ? `Relevant results / results returned = ${found}/${k}.` : `Relevant results / all relevant documents = ${found}/${rel}.`,
    };
  },
  (r) => {
    const n = r.int(3, 7);
    const k = r.int(0, n);
    const ways = choose(n, k);
    const den = 2 ** n;
    return { text: `A fair coin is flipped ${n} times. What is the probability of exactly ${k} heads?`, answer: ways / den, display: frac(ways, den), explanation: `C(${n}, ${k}) = ${ways} sequences out of 2^${n} = ${den}.` };
  },
  (r) => {
    const s = r.int(2, 12);
    const ways = 6 - Math.abs(s - 7);
    return { text: `Two fair dice are rolled. What is the probability that they sum to ${s}?`, answer: ways / 36, display: frac(ways, 36), explanation: `${ways} of the 36 equally likely outcomes sum to ${s}.` };
  },
];

const GAUNTLET_2: Gen[] = [
  (r) => {
    const c = confusion(r);
    const num = 2 * c.tp;
    const den = 2 * c.tp + c.fp + c.fn;
    return { text: `Results: ${c.text}. What is the F1 score?`, answer: num / den, display: frac(num, den), explanation: `F1 = 2TP / (2TP + FP + FN) = ${num}/${den}, the harmonic mean of precision and recall.` };
  },
  (r) => {
    const c = confusion(r);
    const which = r.choice(['false positive rate', 'specificity'] as const);
    const [num, den] = which === 'specificity' ? [c.tn, c.tn + c.fp] : [c.fp, c.fp + c.tn];
    return {
      text: `Results: ${c.text}. What is the ${which}?`,
      answer: num / den,
      display: frac(num, den),
      explanation: which === 'specificity' ? `TN / (TN + FP) = ${c.tn}/${c.tn + c.fp}.` : `FP / (FP + TN) = ${c.fp}/${c.fp + c.tn}: the x-axis of the ROC curve.`,
    };
  },
  (r) => {
    const [P, S, F] = r.choice([
      [1, 99, 1],
      [1, 90, 10],
      [2, 98, 2],
      [5, 90, 5],
      [10, 90, 10],
      [1, 95, 5],
      [20, 80, 20],
    ]);
    const num = P * S;
    const den = P * S + (100 - P) * F;
    return {
      text: `A fraud model flags ${S}% of real fraud and ${F}% of legitimate transactions. ${P}% of transactions are fraud. If a transaction is flagged, what is the probability it is fraud?`,
      answer: num / den,
      display: `${frac(num, den)} ≈ ${dec(num / den)}`,
      explanation: `Bayes: (${P}% × ${S}%) / (${P}% × ${S}% + ${100 - P}% × ${F}%). Rare positives make even good detectors produce many false alarms.`,
    };
  },
  (r) => {
    const dists = [
      { p: '(1/2, 1/2)', h: 1 },
      { p: '(1/2, 1/4, 1/4)', h: 1.5 },
      { p: '(1/4, 1/4, 1/4, 1/4)', h: 2 },
      { p: '(1/2, 1/4, 1/8, 1/8)', h: 1.75 },
      { p: 'uniform over 8 outcomes', h: 3 },
      { p: '(1/2, 1/8, 1/8, 1/8, 1/8)', h: 2 },
    ];
    const d = r.choice(dists);
    return { text: `What is the entropy, in bits, of the distribution ${d.p}?`, answer: d.h, display: String(d.h), explanation: 'H = −Σ p log₂ p. Each outcome with probability 2^(−k) contributes k · 2^(−k) bits.' };
  },
  (r) => {
    const k = r.choice([2, 5, 10, 20, 50, 100]);
    return {
      text: `A language model's average cross-entropy on a test set is ln ${k} nats per token. What is its perplexity?`,
      answer: k,
      display: String(k),
      explanation: `Perplexity = exp(cross-entropy) = exp(ln ${k}) = ${k}: as uncertain as a uniform choice among ${k} tokens.`,
    };
  },
  (r) => {
    const p = r.choice([0.1, 0.2, 0.25, 0.5]);
    return {
      text: `With inverted dropout at rate p = ${p}, by what factor are the kept activations scaled during training?`,
      answer: 1 / (1 - p),
      display: frac(100, Math.round((1 - p) * 100)),
      explanation: `Divide by the keep probability 1 − p = ${1 - p}, so the expected activation is unchanged and inference needs no rescaling.`,
    };
  },
  (r) => {
    const [pn, pd, rn, rd] = r.choice([
      [1, 2, 1, 2],
      [3, 5, 3, 10],
      [2, 3, 1, 3],
      [3, 4, 1, 4],
      [4, 5, 2, 5],
      [1, 2, 1, 6],
    ]);
    const P = pn / pd;
    const R = rn / rd;
    const f1 = (2 * P * R) / (P + R);
    const num = 2 * pn * rn;
    const den = pn * rd + rn * pd;
    return { text: `Precision is ${pn}/${pd} and recall is ${rn}/${rd}. What is F1?`, answer: f1, display: frac(num, den), explanation: 'F1 = 2PR / (P + R), the harmonic mean, which punishes the weaker of the two.' };
  },
  (r) => {
    const n = r.int(2, 5);
    const num = 6 ** n - 5 ** n;
    const den = 6 ** n;
    return { text: `What is the probability of at least one six in ${n} rolls of a fair die?`, answer: num / den, display: frac(num, den), explanation: `Complement: 1 − (5/6)^${n}.` };
  },
];

const GAUNTLET_3: Gen[] = [
  (r) => {
    const m = r.choice([2, 3, 5, 10, 20]);
    const ans = 1 - 0.95 ** m;
    return {
      text: `You check ${m} independent metrics in an A/B test, each at significance level 0.05, and the change truly does nothing. What is the probability that at least one metric looks "significant"?`,
      answer: ans,
      display: `1 − 0.95^${m} ≈ ${dec(ans)}`,
      explanation: 'The multiple-comparisons trap: each test has a 5% false-positive chance, so with many metrics a false win becomes likely. Correct with Bonferroni or a pre-registered primary metric.',
    };
  },
  (r) => {
    // AUC = P(random positive scores above random negative).
    const scores = r.shuffle([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]).slice(0, 6);
    const pos = scores.slice(0, 3).sort((a, b) => b - a);
    const neg = scores.slice(3).sort((a, b) => b - a);
    let wins = 0;
    for (const p of pos) for (const n of neg) if (p > n) wins++;
    return {
      text: `Positives score ${pos.join(', ')}; negatives score ${neg.join(', ')}. What is the ROC AUC?`,
      answer: wins / 9,
      display: frac(wins, 9),
      explanation: `AUC is the chance a random positive outranks a random negative: ${wins} of the 9 positive–negative pairs are ordered correctly.`,
    };
  },
  (r) => {
    const p = r.choice([0.6, 0.7, 0.8, 0.9]);
    const ans = p ** 3 + 3 * p * p * (1 - p);
    return {
      text: `Three independent classifiers are each right with probability ${p}. What is the probability that their majority vote is right?`,
      answer: ans,
      display: dec(ans, 4),
      explanation: `At least two of three right: p³ + 3p²(1 − p) = ${dec(ans, 4)}. Independence is what makes ensembles beat their members; correlated errors erase the gain.`,
    };
  },
  (r) => {
    const [a, b, c] = r.choice([
      [1, 2, 5],
      [1, 3, 4],
      [2, 3, 5],
      [1, 1, 2],
      [1, 2, 3],
      [1, 4, 5],
    ]);
    const la = a === 1 ? '0' : `ln ${a}`;
    return {
      text: `A 3-class model outputs logits [${la}, ln ${b}, ln ${c}]. What softmax probability does it give the last class?`,
      answer: c / (a + b + c),
      display: frac(c, a + b + c),
      explanation: `Exponentiate the logits to get ${a}, ${b}, ${c}, then normalise: ${c}/${a + b + c}.`,
    };
  },
  (r) => {
    const n = r.choice([2, 3, 4]);
    const num = 6 ** n - 5 ** n;
    const den = 6 ** (n - 1);
    return {
      text: `A fair die is rolled ${n} times. What is the expected number of distinct faces that appear?`,
      answer: num / den,
      display: frac(num, den),
      explanation: `Indicators: each face appears with probability 1 − (5/6)^${n}, so the answer is 6(1 − (5/6)^${n}).`,
    };
  },
  (r) => {
    const k = r.choice([2, 4, 5, 10]);
    const ans = 1 - (1 - 1 / k) ** k;
    return {
      text: `Bagging draws a bootstrap sample of n = ${k} rows with replacement from ${k} rows. What is the probability that a given row is included at least once?`,
      answer: ans,
      display: `1 − (1 − 1/${k})^${k} ≈ ${dec(ans)}`,
      explanation: 'Each draw misses the row with probability 1 − 1/n. As n grows this tends to 1 − 1/e ≈ 0.632, which is why about a third of rows are "out of bag".',
    };
  },
];

export function gauntletQuestion(r: Random, score: number): GauntletQuestion {
  const level: 1 | 2 | 3 = score < 4 ? 1 : score < 10 ? (r.next() < 0.5 ? 1 : 2) : r.next() < 0.4 ? 2 : 3;
  const pool = level === 1 ? GAUNTLET_1 : level === 2 ? GAUNTLET_2 : GAUNTLET_3;
  return { ...r.choice(pool)(r), level };
}

export const GAUNTLET_GENERATOR_COUNT = GAUNTLET_1.length + GAUNTLET_2.length + GAUNTLET_3.length;

/* ============================== Tensor shapes ============================== */

export interface ShapeQuestion {
  /** PyTorch-style code. The learner gives the shape of the last line's result. */
  code: string[];
  /** The answer, e.g. [32, 10]; an empty array means a scalar (shape ()). */
  answer: number[];
  explanation: string;
}

const show = (s: number[]) => `(${s.join(', ')}${s.length === 1 ? ',' : ''})`;

/** Output size of a convolution or pooling layer along one dimension. */
export function convOut(size: number, kernel: number, stride: number, padding: number): number {
  return Math.floor((size + 2 * padding - kernel) / stride) + 1;
}

type ShapeGen = (r: Random) => ShapeQuestion;

const SHAPES: ShapeGen[] = [
  (r) => {
    const [B, din, dout] = [r.choice([8, 16, 32, 64]), r.choice([64, 128, 256, 512]), r.choice([10, 32, 100, 256])];
    return { code: [`x = torch.randn(${B}, ${din})`, `layer = nn.Linear(${din}, ${dout})`, 'y = layer(x)'], answer: [B, dout], explanation: 'A linear layer maps the last dimension from in_features to out_features and leaves every other dimension alone.' };
  },
  (r) => {
    const [B, T, din, dout] = [r.choice([4, 8, 16]), r.choice([32, 128, 512]), r.choice([256, 512, 768]), r.choice([1024, 2048, 3072])];
    return { code: [`x = torch.randn(${B}, ${T}, ${din})`, `y = nn.Linear(${din}, ${dout})(x)`], answer: [B, T, dout], explanation: 'Linear layers act on the last dimension only, so batch and sequence dimensions pass straight through.' };
  },
  (r) => {
    const [m, k, n] = [r.choice([3, 5, 8, 16]), r.choice([4, 7, 32, 64]), r.choice([2, 6, 10, 128])];
    return { code: [`A = torch.randn(${m}, ${k})`, `B = torch.randn(${k}, ${n})`, 'C = A @ B'], answer: [m, n], explanation: `(m, k) @ (k, n) → (m, n): the shared inner dimension ${k} is summed away.` };
  },
  (r) => {
    const [b, m, k, n] = [r.choice([2, 4, 8]), r.choice([10, 16, 20]), r.choice([32, 64]), r.choice([5, 8, 128])];
    return { code: [`A = torch.randn(${b}, ${m}, ${k})`, `W = torch.randn(${k}, ${n})`, 'C = A @ W'], answer: [b, m, n], explanation: 'matmul broadcasts the 2-D matrix across the batch: (b, m, k) @ (k, n) → (b, m, n).' };
  },
  (r) => {
    const [B, T, D] = [r.choice([2, 4, 32]), r.choice([10, 50, 128]), r.choice([16, 64, 512])];
    return { code: [`a = torch.randn(${B}, 1, ${D})`, `b = torch.randn(${T}, ${D})`, 'c = a + b'], answer: [B, T, D], explanation: 'Broadcasting aligns shapes from the right; size-1 and missing dimensions stretch to match.' };
  },
  (r) => {
    const [B, T, D] = [r.choice([2, 8, 16]), r.choice([12, 64, 256]), r.choice([32, 128, 768])];
    return { code: [`x = torch.randn(${B}, ${T}, ${D})`, 'y = x.transpose(1, 2)'], answer: [B, D, T], explanation: 'transpose(1, 2) swaps dimensions 1 and 2.' };
  },
  (r) => {
    const [B, T, H] = [r.choice([2, 4, 8]), r.choice([16, 64, 128]), r.choice([4, 8, 12])];
    const dh = r.choice([16, 32, 64]);
    const D = H * dh;
    return {
      code: [`x = torch.randn(${B}, ${T}, ${D})`, `x = x.view(${B}, ${T}, ${H}, ${dh})`, 'x = x.permute(0, 2, 1, 3)'],
      answer: [B, H, T, dh],
      explanation: `Splitting ${D} into ${H} heads of ${dh}, then moving the head dimension forward: the standard multi-head attention reshape.`,
    };
  },
  (r) => {
    const [B, H, T, d] = [r.choice([2, 4]), r.choice([8, 12, 16]), r.choice([64, 128, 256]), r.choice([32, 64])];
    return {
      code: [`q = torch.randn(${B}, ${H}, ${T}, ${d})`, `k = torch.randn(${B}, ${H}, ${T}, ${d})`, 'scores = q @ k.transpose(-2, -1)'],
      answer: [B, H, T, T],
      explanation: `Every query position attends to every key position, so the score matrix is ${T} × ${T} per head. This quadratic size is why long contexts are expensive.`,
    };
  },
  (r) => {
    const [B, H, T, d] = [r.choice([2, 4]), r.choice([8, 12]), r.choice([64, 128]), r.choice([32, 64])];
    return {
      code: [`attn = torch.softmax(torch.randn(${B}, ${H}, ${T}, ${T}), dim=-1)`, `v = torch.randn(${B}, ${H}, ${T}, ${d})`, 'out = attn @ v', `out = out.transpose(1, 2).reshape(${B}, ${T}, -1)`],
      answer: [B, T, H * d],
      explanation: `attn @ v gives (B, H, T, d); moving heads next to d and merging them gives (B, T, H·d) = (${B}, ${T}, ${H * d}).`,
    };
  },
  (r) => {
    const N = r.choice([1, 8, 16, 32]);
    const Cin = r.choice([1, 3, 16]);
    const Cout = r.choice([8, 32, 64]);
    const size = r.choice([28, 32, 64, 224]);
    const [k, s, p] = r.choice([
      [3, 1, 1],
      [3, 1, 0],
      [5, 1, 2],
      [3, 2, 1],
      [7, 2, 3],
      [1, 1, 0],
    ]);
    const o = convOut(size, k, s, p);
    return {
      code: [`x = torch.randn(${N}, ${Cin}, ${size}, ${size})`, `conv = nn.Conv2d(${Cin}, ${Cout}, kernel_size=${k}, stride=${s}, padding=${p})`, 'y = conv(x)'],
      answer: [N, Cout, o, o],
      explanation: `Output size = ⌊(${size} + 2·${p} − ${k}) / ${s}⌋ + 1 = ${o}, and the channels become ${Cout}.`,
    };
  },
  (r) => {
    const [N, C, size] = [r.choice([4, 16, 32]), r.choice([16, 32, 64]), r.choice([8, 16, 28, 32])];
    return { code: [`x = torch.randn(${N}, ${C}, ${size}, ${size})`, 'y = nn.MaxPool2d(2)(x)'], answer: [N, C, size / 2, size / 2], explanation: 'A 2 × 2 max-pool with the default stride of 2 halves the height and width and keeps the channels.' };
  },
  (r) => {
    const [N, C, h] = [r.choice([4, 16, 64]), r.choice([8, 16, 32]), r.choice([4, 7, 8])];
    return { code: [`x = torch.randn(${N}, ${C}, ${h}, ${h})`, 'y = x.flatten(1)'], answer: [N, C * h * h], explanation: `flatten(1) keeps the batch dimension and multiplies the rest: ${C} × ${h} × ${h} = ${C * h * h}.` };
  },
  (r) => {
    const [V, D, B, T] = [r.choice([1000, 32000, 50257]), r.choice([64, 512, 768]), r.choice([2, 8, 16]), r.choice([10, 128, 1024])];
    return { code: [`emb = nn.Embedding(${V}, ${D})`, `tokens = torch.randint(0, ${V}, (${B}, ${T}))`, 'x = emb(tokens)'], answer: [B, T, D], explanation: 'Each integer token id is replaced by its D-dimensional vector, adding a trailing dimension. The vocabulary size does not appear in the output.' };
  },
  (r) => {
    const [B, T, D] = [r.choice([4, 8, 32]), r.choice([16, 50, 128]), r.choice([64, 256, 768])];
    const keep = r.next() < 0.4;
    return {
      code: [`x = torch.randn(${B}, ${T}, ${D})`, `y = x.mean(dim=1${keep ? ', keepdim=True' : ''})`],
      answer: keep ? [B, 1, D] : [B, D],
      explanation: keep ? 'keepdim=True leaves the reduced dimension in place with size 1, which keeps the result broadcastable against x.' : 'Averaging over dim 1 removes it, which is mean pooling over the sequence.',
    };
  },
  (r) => {
    const [B, T, D1, D2] = [r.choice([2, 8]), r.choice([10, 64]), r.choice([32, 128]), r.choice([16, 64, 256])];
    return { code: [`a = torch.randn(${B}, ${T}, ${D1})`, `b = torch.randn(${B}, ${T}, ${D2})`, 'c = torch.cat([a, b], dim=-1)'], answer: [B, T, D1 + D2], explanation: 'cat joins along an existing dimension, so the last dimensions add; every other dimension must already match.' };
  },
  (r) => {
    const [n, B, D] = [r.choice([3, 4, 5]), r.choice([8, 16]), r.choice([10, 64])];
    return { code: [`xs = [torch.randn(${B}, ${D}) for _ in range(${n})]`, 'y = torch.stack(xs, dim=0)'], answer: [n, B, D], explanation: 'stack adds a new dimension, unlike cat, which grows an existing one.' };
  },
  (r) => {
    const [B, D] = [r.choice([8, 32, 64]), r.choice([10, 128, 512])];
    return { code: [`x = torch.randn(${B}, ${D})`, 'y = x.unsqueeze(1)'], answer: [B, 1, D], explanation: 'unsqueeze(1) inserts a size-1 dimension at position 1.' };
  },
  (r) => {
    const [B, C] = [r.choice([16, 32, 128]), r.choice([10, 100, 1000])];
    return {
      code: [`logits = torch.randn(${B}, ${C})`, `targets = torch.randint(0, ${C}, (${B},))`, 'loss = F.cross_entropy(logits, targets)'],
      answer: [],
      explanation: 'With the default reduction="mean" the loss is averaged over the batch into a single scalar, shape (). That is what .backward() needs.',
    };
  },
  (r) => {
    const [B, T, D] = [r.choice([2, 8, 16]), r.choice([16, 128]), r.choice([256, 768])];
    return { code: [`x = torch.randn(${B}, ${T}, ${D})`, `y = nn.LayerNorm(${D})(x)`], answer: [B, T, D], explanation: 'Normalisation layers never change the shape; LayerNorm normalises over the last dimension.' };
  },
  (r) => {
    const [b, i, j, k] = [r.choice([2, 4, 8]), r.choice([3, 5, 10]), r.choice([7, 16]), r.choice([2, 6, 32])];
    return { code: [`A = torch.randn(${b}, ${i}, ${j})`, `B = torch.randn(${b}, ${j}, ${k})`, "C = torch.einsum('bij,bjk->bik', A, B)"], answer: [b, i, k], explanation: 'In einsum, indices that disappear from the output (here j) are summed over. This one is a batched matrix multiply.' };
  },
  (r) => {
    const [B, T, V] = [r.choice([2, 4, 8]), r.choice([16, 64, 256]), r.choice([1000, 32000, 50257])];
    return { code: [`logits = torch.randn(${B}, ${T}, ${V})`, 'next_ids = logits.argmax(dim=-1)'], answer: [B, T], explanation: 'argmax over the vocabulary picks one token id per position, removing the last dimension.' };
  },
  (r) => {
    const [B, T, D] = [r.choice([4, 8, 16]), r.choice([32, 128]), r.choice([256, 768, 1024])];
    return { code: [`h = torch.randn(${B}, ${T}, ${D})`, 'last = h[:, -1, :]'], answer: [B, D], explanation: 'Indexing with a single integer removes that dimension: the last position of every sequence, as used to predict the next token.' };
  },
];

export function shapeQuestion(r: Random): ShapeQuestion {
  return r.choice(SHAPES)(r);
}

export const SHAPE_GENERATOR_COUNT = SHAPES.length;
export const showShape = show;

/** Parse "32, 10", "(32, 10)", "[32,10]", "torch.Size([32, 10])" or "()"/"scalar". Returns null if unreadable. */
export function parseShape(input: string): number[] | null {
  const s = input.trim().toLowerCase().replace(/torch\.size/g, '');
  if (/^(scalar|0-?d)$/.test(s.trim())) return [];
  if (/^[\s()[\]]*$/.test(s) && /[([]/.test(s)) return [];
  if (/[^\d\s,()[\]x×]/.test(s)) return null;
  const nums = s.match(/\d+/g);
  return nums ? nums.map((n) => parseInt(n, 10)) : null;
}

export function sameShape(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/* =============================== Napkin math =============================== */

export interface NapkinQuestion {
  text: string;
  answer: number;
  /** Unit shown next to the answer box, e.g. "GB". */
  unit: string;
  kind: string;
  explanation: string;
}

/** Napkin answers count when they land within this relative error. */
export const NAPKIN_TOLERANCE = 0.25;

const BYTES: Record<string, number> = { fp32: 4, bf16: 2, fp16: 2, int8: 1, int4: 0.5 };

type NapkinGen = (r: Random, hard: boolean) => NapkinQuestion;

const NAPKIN: NapkinGen[] = [
  (r) => {
    const p = r.choice([1, 3, 7, 8, 13, 34, 70, 175, 405]);
    const dtype = r.choice(['fp32', 'bf16', 'int8', 'int4']);
    const gb = p * BYTES[dtype];
    return {
      text: `How much memory do the weights of a ${p}B-parameter model take in ${dtype}?`,
      answer: gb,
      unit: 'GB',
      kind: 'Model memory',
      explanation: `${p}B parameters × ${BYTES[dtype]} byte${BYTES[dtype] === 1 ? '' : 's'} = ${gb} GB. Bytes per parameter: fp32 4, bf16 2, int8 1, int4 ½.`,
    };
  },
  (r, hard) => {
    const p = r.choice([1, 3, 7, 13, 70]);
    return {
      text: `Training a ${p}B model with Adam in mixed precision: roughly how much memory do weights, gradients and optimizer states need, before activations?${hard ? '' : ' (Use about 16 bytes per parameter.)'}`,
      answer: p * 16,
      unit: 'GB',
      kind: 'Training memory',
      explanation: `About 16 bytes/parameter: bf16 weights (2) + bf16 gradients (2) + fp32 master weights (4) + Adam's two moments (4 + 4). ${p}B × 16 = ${p * 16} GB, which is why big models are sharded across GPUs.`,
    };
  },
  (r, hard) => {
    const n = r.choice([1, 7, 13, 70]);
    const d = r.choice([0.1, 1, 2, 15]);
    const flops = 6 * n * 1e9 * d * 1e12;
    return {
      text: `How many FLOPs does it take to train a ${n}B-parameter model on ${d >= 1 ? `${d} trillion` : `${d * 1000} billion`} tokens? Answer in units of 10²¹ FLOPs.${hard ? '' : ' (Use FLOPs ≈ 6 × parameters × tokens.)'}`,
      answer: flops / 1e21,
      unit: '× 10²¹ FLOPs',
      kind: 'Training compute',
      explanation: `6ND: 2 FLOPs per parameter per token forward, 4 backward. 6 × ${n}e9 × ${d}e12 = ${(flops / 1e21).toPrecision(3)} × 10²¹.`,
    };
  },
  (r) => {
    const [n, d, gpus] = r.choice([
      [7, 1, 1000],
      [7, 2, 512],
      [70, 2, 4096],
      [13, 1, 1024],
      [1, 0.5, 64],
    ]);
    const perGpu = 400e12;
    const seconds = (6 * n * 1e9 * d * 1e12) / (gpus * perGpu);
    const days = seconds / 86400;
    return {
      text: `A ${n}B model is trained on ${d >= 1 ? `${d}T` : `${d * 1000}B`} tokens using ${gpus.toLocaleString('en-US')} GPUs that each sustain 400 TFLOP/s. About how many days does training take?`,
      answer: days,
      unit: 'days',
      kind: 'Training time',
      explanation: `6ND = ${(6 * n * d).toPrecision(3)} × 10²¹ FLOPs; the cluster does ${gpus} × 4 × 10¹⁴ FLOP/s, so ≈ ${seconds.toPrecision(3)} s ≈ ${days.toPrecision(3)} days.`,
    };
  },
  (r) => {
    const n = r.choice([1, 7, 13, 70, 405]);
    return {
      text: `Roughly how many FLOPs does a dense ${n}B-parameter model spend to generate one token? Answer in GFLOPs.`,
      answer: 2 * n,
      unit: 'GFLOPs',
      kind: 'Inference compute',
      explanation: `About 2 FLOPs per parameter per token (one multiply and one add): 2 × ${n}B = ${2 * n} GFLOPs.`,
    };
  },
  (r) => {
    const [n, bw] = r.choice([
      [7, 2],
      [8, 3.35],
      [13, 2],
      [70, 3.35],
      [3, 1],
    ]);
    const gb = n * 2;
    const tps = (bw * 1000) / gb;
    return {
      text: `A ${n}B model in bf16 runs at batch size 1 on a GPU with ${bw} TB/s of memory bandwidth. About how many tokens per second can it generate?`,
      answer: tps,
      unit: 'tokens/s',
      kind: 'Decode speed',
      explanation: `At batch 1, decoding is memory-bound: every token reads all ${gb} GB of weights. ${bw * 1000} GB/s ÷ ${gb} GB ≈ ${tps.toFixed(0)} tokens/s. Batching amortises those reads.`,
    };
  },
  (r) => {
    const [L, kv, hd, ctx] = r.choice([
      [32, 8, 128, 8192],
      [32, 32, 128, 4096],
      [80, 8, 128, 32768],
      [24, 16, 64, 2048],
      [40, 8, 128, 131072],
    ]);
    const bytes = 2 * L * kv * hd * 2 * ctx;
    return {
      text: `A model has ${L} layers, ${kv} key-value heads of dimension ${hd}, and stores its KV cache in bf16. How big is the cache for one ${ctx.toLocaleString('en-US')}-token sequence?`,
      answer: bytes / 1e9,
      unit: 'GB',
      kind: 'KV cache',
      explanation: `2 (K and V) × ${L} layers × ${kv} heads × ${hd} dims × 2 bytes × ${ctx} tokens ≈ ${(bytes / 1e9).toPrecision(3)} GB. Grouped-query attention shrinks the cache by using fewer KV heads.`,
    };
  },
  (r) => {
    const words = r.choice([300, 750, 1500, 3000, 75000]);
    return {
      text: `About how many tokens is ${words.toLocaleString('en-US')} words of English text? (A common rule: one token ≈ ¾ of a word.)`,
      answer: words / 0.75,
      unit: 'tokens',
      kind: 'Tokens',
      explanation: `${words} ÷ 0.75 ≈ ${Math.round(words / 0.75)} tokens. Code and non-English text usually need more tokens per word.`,
    };
  },
  (r, hard) => {
    const n = r.choice([1, 7, 10, 70, 100]);
    return {
      text: `Under the Chinchilla rule of thumb, how many training tokens are compute-optimal for a ${n}B-parameter model? Answer in billions.${hard ? '' : ' (About 20 tokens per parameter.)'}`,
      answer: 20 * n,
      unit: 'B tokens',
      kind: 'Scaling laws',
      explanation: `≈ 20 tokens per parameter: ${n}B × 20 = ${20 * n}B tokens. Modern models often train far longer than this, trading training compute for a smaller, cheaper-to-serve model.`,
    };
  },
  (r) => {
    const t = r.choice([1, 2, 15]);
    return {
      text: `A corpus of ${t} trillion tokens is stored as 16-bit token ids. How much disk does it need, in TB?`,
      answer: t * 2,
      unit: 'TB',
      kind: 'Data size',
      explanation: `${t}e12 tokens × 2 bytes = ${t * 2} TB. A uint16 id covers vocabularies up to 65,536 tokens; bigger vocabularies need 32 bits.`,
    };
  },
  (r) => {
    const [v, d] = r.choice([
      [32000, 4096],
      [50000, 768],
      [128000, 4096],
      [50257, 1024],
    ]);
    return {
      text: `How many parameters are in an embedding table with a ${v.toLocaleString('en-US')}-token vocabulary and width ${d}? Answer in millions.`,
      answer: (v * d) / 1e6,
      unit: 'M params',
      kind: 'Parameters',
      explanation: `${v} × ${d} = ${((v * d) / 1e6).toFixed(1)}M. Large vocabularies make the embedding a big share of a small model.`,
    };
  },
  (r) => {
    const n = r.choice([1024, 2048, 4096, 8192]);
    const g = (2 * n ** 3) / 1e9;
    return {
      text: `How many FLOPs does multiplying two ${n} × ${n} matrices take? Answer in GFLOPs.`,
      answer: g,
      unit: 'GFLOPs',
      kind: 'Matmul',
      explanation: `2n³ (a multiply and an add for each of n² outputs × n terms) = ${g.toPrecision(3)} GFLOPs.`,
    };
  },
  (r) => {
    const [gpus, days, price] = r.choice([
      [1000, 30, 2],
      [256, 14, 3],
      [8, 7, 4],
      [2048, 60, 2],
    ]);
    const cost = gpus * days * 24 * price;
    return {
      text: `You rent ${gpus.toLocaleString('en-US')} GPUs for ${days} days at $${price} per GPU-hour. What does it cost, in thousands of dollars?`,
      answer: cost / 1000,
      unit: '$ thousands',
      kind: 'Cost',
      explanation: `${gpus} × ${days} × 24 h × $${price} = $${cost.toLocaleString('en-US')}.`,
    };
  },
  (r, hard) => {
    const [L, d] = r.choice([
      [12, 768],
      [24, 1024],
      [32, 4096],
      [80, 8192],
      [48, 6144],
    ]);
    const p = (12 * L * d * d) / 1e9;
    return {
      text: `A transformer has ${L} layers of width ${d}. Roughly how many parameters do its layers hold, ignoring embeddings? Answer in billions.${hard ? '' : ' (Use 12 · layers · width².)'}`,
      answer: p,
      unit: 'B params',
      kind: 'Parameters',
      explanation: `Each layer has ≈ 4d² in attention (Q, K, V, output) and ≈ 8d² in a 4×-wide MLP, so 12 × ${L} × ${d}² ≈ ${p.toPrecision(3)}B.`,
    };
  },
  (r) => {
    const size = r.choice([224, 256, 512]);
    const dtype = r.choice(['fp32', 'uint8']);
    const bytes = size * size * 3 * (dtype === 'fp32' ? 4 : 1);
    return {
      text: `How much memory does one ${size} × ${size} RGB image take as ${dtype}, in KB?`,
      answer: bytes / 1000,
      unit: 'KB',
      kind: 'Data size',
      explanation: `${size} × ${size} × 3 channels × ${dtype === 'fp32' ? 4 : 1} byte${dtype === 'fp32' ? 's' : ''} = ${bytes.toLocaleString('en-US')} bytes ≈ ${Math.round(bytes / 1000)} KB.`,
    };
  },
  (r) => {
    const [T, H] = r.choice([
      [4096, 32],
      [8192, 32],
      [2048, 16],
      [32768, 8],
    ]);
    const gb = (T * T * H * 2) / 1e9;
    return {
      text: `Naive attention materialises the full score matrix. For one layer with ${H} heads, a ${T.toLocaleString('en-US')}-token sequence and fp16 scores, how big is it, in GB?`,
      answer: gb,
      unit: 'GB',
      kind: 'Attention memory',
      explanation: `T² × heads × 2 bytes = ${T}² × ${H} × 2 ≈ ${gb.toPrecision(3)} GB per layer. FlashAttention avoids storing it by computing attention in tiles.`,
    };
  },
  (r) => {
    const [tps, tokens] = r.choice([
      [3000, 100],
      [5000, 300],
      [10000, 1000],
    ]);
    const gpuDays = (tokens * 1e9) / tps / 86400;
    return {
      text: `One GPU trains at ${tps.toLocaleString('en-US')} tokens per second. How many GPU-days does a ${tokens}B-token run take?`,
      answer: gpuDays,
      unit: 'GPU-days',
      kind: 'Training time',
      explanation: `${tokens}e9 ÷ ${tps} ≈ ${((tokens * 1e9) / tps).toPrecision(3)} GPU-seconds ÷ 86,400 ≈ ${gpuDays.toPrecision(3)} GPU-days.`,
    };
  },
];

export function napkinQuestion(r: Random, hard: boolean): NapkinQuestion {
  return r.choice(NAPKIN)(r, hard);
}

export const NAPKIN_GENERATOR_COUNT = NAPKIN.length;

/** Napkin grading: within 25% of the reference answer. */
export function napkinCorrect(given: number, answer: number): boolean {
  return Number.isFinite(given) && Math.abs(given - answer) <= NAPKIN_TOLERANCE * Math.abs(answer);
}
