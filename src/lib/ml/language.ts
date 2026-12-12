/** Language-model maths behind the labs: BPE, n-gram language models, sampling, attention, embeddings, retrieval. */
import { Random } from '../random';

/* -------------------------------- Tokenisation ------------------------------ */

/** GPT-2-style pre-tokenisation: words keep their leading space; digits and punctuation split off. */
export function pretokenize(text: string): string[] {
  return text.match(/ ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+/g) ?? [];
}

export type Merge = [string, string];

/** Learn byte-pair-encoding merges: repeatedly fuse the most frequent adjacent pair of symbols. */
export function bpeTrain(text: string, numMerges: number): Merge[] {
  const wordCounts = new Map<string, number>();
  for (const w of pretokenize(text)) wordCounts.set(w, (wordCounts.get(w) ?? 0) + 1);
  let words = [...wordCounts.entries()].map(([w, c]) => ({ symbols: [...w], count: c }));
  const merges: Merge[] = [];
  for (let m = 0; m < numMerges; m++) {
    const pairs = new Map<string, number>();
    for (const { symbols, count } of words) {
      for (let i = 0; i < symbols.length - 1; i++) {
        const key = symbols[i] + '\u0000' + symbols[i + 1];
        pairs.set(key, (pairs.get(key) ?? 0) + count);
      }
    }
    let best = '';
    let bestCount = 1;
    for (const [k, c] of pairs) {
      if (c > bestCount || (c === bestCount && best && k < best)) {
        best = k;
        bestCount = c;
      }
    }
    if (!best) break;
    const [a, b] = best.split('\u0000');
    merges.push([a, b]);
    words = words.map(({ symbols, count }) => ({ symbols: applyMerge(symbols, a, b), count }));
  }
  return merges;
}

function applyMerge(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < symbols.length; i++) {
    if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(symbols[i]);
  }
  return out;
}

/** Tokenise text by applying the learned merges, in order, inside each pre-token. */
export function bpeEncode(text: string, merges: readonly Merge[]): string[] {
  const out: string[] = [];
  for (const w of pretokenize(text)) {
    let symbols = [...w];
    for (const [a, b] of merges) {
      if (symbols.length < 2) break;
      symbols = applyMerge(symbols, a, b);
    }
    out.push(...symbols);
  }
  return out;
}

/* ------------------------- Character n-gram language model ------------------- */

export interface NgramModel {
  order: number;
  /** counts[k] maps a context of length k to next-character counts. */
  counts: Map<string, Map<string, number>>[];
  vocab: string[];
}

export function trainNgram(text: string, order: number): NgramModel {
  const counts: Map<string, Map<string, number>>[] = Array.from({ length: order + 1 }, () => new Map());
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    for (let k = 0; k <= order; k++) {
      if (i - k < 0) break;
      const ctx = text.slice(i - k, i);
      let m = counts[k].get(ctx);
      if (!m) counts[k].set(ctx, (m = new Map()));
      m.set(ch, (m.get(ch) ?? 0) + 1);
    }
  }
  const vocab = [...(counts[0].get('')?.keys() ?? [])].sort();
  return { order, counts, vocab };
}

export interface TokenProb {
  token: string;
  p: number;
}

/** Next-character distribution, backing off to shorter contexts when the full one was never seen. */
export function nextDist(model: NgramModel, context: string): TokenProb[] {
  for (let k = Math.min(model.order, context.length); k >= 0; k--) {
    const m = model.counts[k].get(context.slice(context.length - k));
    if (m && m.size) {
      const total = [...m.values()].reduce((s, v) => s + v, 0);
      return [...m.entries()].map(([token, c]) => ({ token, p: c / total })).sort((a, b) => b.p - a.p);
    }
  }
  return [];
}

/** Reshape a distribution the way decoders do: temperature, then top-k, then top-p (nucleus). */
export function shapeDist(dist: readonly TokenProb[], opts: { temperature: number; topK?: number; topP?: number }): TokenProb[] {
  if (!dist.length) return [];
  const T = Math.max(opts.temperature, 1e-3);
  const logits = dist.map((d) => Math.log(Math.max(d.p, 1e-300)) / T);
  const mx = Math.max(...logits);
  let out = dist.map((d, i) => ({ token: d.token, p: Math.exp(logits[i] - mx) })).sort((a, b) => b.p - a.p);
  if (opts.topK && opts.topK > 0) out = out.slice(0, opts.topK);
  let z = out.reduce((s, d) => s + d.p, 0);
  out = out.map((d) => ({ ...d, p: d.p / z }));
  if (opts.topP !== undefined && opts.topP < 1) {
    let cum = 0;
    const kept: TokenProb[] = [];
    for (const d of out) {
      kept.push(d);
      cum += d.p;
      if (cum >= opts.topP) break;
    }
    z = kept.reduce((s, d) => s + d.p, 0);
    out = kept.map((d) => ({ ...d, p: d.p / z }));
  }
  return out;
}

export function sampleToken(dist: readonly TokenProb[], rng: Random): string {
  let u = rng.next();
  for (const d of dist) {
    u -= d.p;
    if (u <= 0) return d.token;
  }
  return dist[dist.length - 1]?.token ?? '';
}

/** Average negative log-likelihood (nats per character) of `text` under the model; exp() of it is perplexity. */
export function crossEntropy(model: NgramModel, text: string): number {
  let nll = 0;
  let n = 0;
  for (let i = 1; i < text.length; i++) {
    const dist = nextDist(model, text.slice(Math.max(0, i - model.order), i));
    const p = dist.find((d) => d.token === text[i])?.p ?? 1e-4;
    nll -= Math.log(p);
    n++;
  }
  return n ? nll / n : 0;
}

/* --------------------------------- Attention -------------------------------- */

export function softmax(xs: readonly number[]): number[] {
  const finite = xs.filter(Number.isFinite);
  const mx = finite.length ? Math.max(...finite) : 0;
  const e = xs.map((x) => (Number.isFinite(x) ? Math.exp(x - mx) : 0));
  const s = e.reduce((a, b) => a + b, 0) || 1;
  return e.map((v) => v / s);
}

/** Scaled dot-product attention for one head: softmax(QKᵀ/√d + mask) V. */
export function attention(Q: readonly number[][], K: readonly number[][], V: readonly number[][], opts: { causal: boolean; scale: boolean; temperature?: number }) {
  const d = Q[0]?.length ?? 1;
  const s = (opts.scale ? 1 / Math.sqrt(d) : 1) / (opts.temperature ?? 1);
  const scores = Q.map((q, i) => K.map((k, j) => (opts.causal && j > i ? -Infinity : q.reduce((acc, v, t) => acc + v * k[t], 0) * s)));
  const weights = scores.map(softmax);
  const out = weights.map((w) => V[0].map((_, c) => w.reduce((acc, wj, j) => acc + wj * V[j][c], 0)));
  return { scores, weights, out };
}

/* ------------------------- Word embeddings from counts ----------------------- */

/** Symmetric co-occurrence counts within a sliding window. */
export function cooccurrence(sentences: readonly string[][], window: number): { vocab: string[]; M: number[][] } {
  const vocab = [...new Set(sentences.flat())].sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  const M = vocab.map(() => new Array(vocab.length).fill(0));
  for (const s of sentences) {
    for (let i = 0; i < s.length; i++) {
      for (let j = Math.max(0, i - window); j <= Math.min(s.length - 1, i + window); j++) {
        if (i !== j) M[index.get(s[i])!][index.get(s[j])!] += 1;
      }
    }
  }
  return { vocab, M };
}

/** Positive pointwise mutual information: how much more often two words co-occur than chance predicts. */
export function ppmi(M: readonly number[][]): number[][] {
  const total = M.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0) || 1;
  const row = M.map((r) => r.reduce((a, b) => a + b, 0));
  return M.map((r, i) => r.map((c, j) => (c > 0 ? Math.max(0, Math.log((c * total) / (row[i] * row[j]))) : 0)));
}

/** Top-k eigenpairs of a symmetric matrix by power iteration with deflation. */
export function topEigen(S: readonly number[][], k: number, rng: Random, iters = 200): { values: number[]; vectors: number[][] } {
  const n = S.length;
  const A = S.map((r) => [...r]);
  const values: number[] = [];
  const vectors: number[][] = [];
  for (let e = 0; e < k; e++) {
    let v = Array.from({ length: n }, () => rng.normal(0, 1));
    let lambda = 0;
    for (let it = 0; it < iters; it++) {
      const w = A.map((r) => r.reduce((s, a, j) => s + a * v[j], 0));
      const norm = Math.hypot(...w) || 1;
      lambda = w.reduce((s, x, i) => s + x * v[i], 0);
      v = w.map((x) => x / norm);
    }
    values.push(lambda);
    vectors.push(v);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) A[i][j] -= lambda * v[i] * v[j];
  }
  return { values, vectors };
}

export function cosine(a: readonly number[], b: readonly number[]): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
}

/* --------------------------------- Retrieval -------------------------------- */

const STOP = new Set('a an and are as at be by for from has have in is it its of on or that the this to was were will with which what when how does do'.split(' '));

/** Lowercased word tokens without stop words. */
export function terms(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((w) => !STOP.has(w));
}

/** Split text into chunks of about `size` words, overlapping by `overlap` words. */
export function chunkWords(text: string, size: number, overlap = 0): string[] {
  const ws = text.split(/\s+/).filter(Boolean);
  const out: string[] = [];
  const step = Math.max(1, size - overlap);
  for (let i = 0; i < ws.length; i += step) {
    out.push(ws.slice(i, i + size).join(' '));
    if (i + size >= ws.length) break;
  }
  return out;
}

/** Okapi BM25 scores of each document for the query. */
export function bm25(docs: readonly string[][], query: readonly string[], k1 = 1.5, b = 0.75): number[] {
  const N = docs.length;
  const avg = docs.reduce((s, d) => s + d.length, 0) / Math.max(1, N);
  const df = new Map<string, number>();
  for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) ?? 0) + 1);
  return docs.map((d) => {
    const tf = new Map<string, number>();
    for (const t of d) tf.set(t, (tf.get(t) ?? 0) + 1);
    let s = 0;
    for (const q of new Set(query)) {
      const f = tf.get(q) ?? 0;
      if (!f) continue;
      const n = df.get(q) ?? 0;
      const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
      s += (idf * f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.length) / avg));
    }
    return s;
  });
}

/** TF-IDF vectors over a shared vocabulary (rows: documents). */
export function tfidf(docs: readonly string[][]): { vocab: string[]; vectors: number[][]; idf: number[] } {
  const vocab = [...new Set(docs.flat())].sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  const df = new Array(vocab.length).fill(0);
  for (const d of docs) for (const t of new Set(d)) df[index.get(t)!]++;
  const idf = df.map((n) => Math.log((1 + docs.length) / (1 + n)) + 1);
  const vectors = docs.map((d) => {
    const v = new Array(vocab.length).fill(0);
    for (const t of d) v[index.get(t)!] += 1;
    return v.map((c, i) => c * idf[i]);
  });
  return { vocab, vectors, idf };
}

/* -------------------------------- Beam search ------------------------------- */

/** The end-of-sequence token. */
export const EOS = '</s>';

/** A language model as a function: the distribution of the next token after a prefix. */
export type NextTokenFn = (prefix: readonly string[]) => readonly (readonly [string, number])[];

export interface Hypothesis {
  tokens: string[];
  /** Sum of the log-probabilities of its tokens. */
  logp: number;
}

export interface BeamCandidate extends Hypothesis {
  /** Probability of the last token given the rest. */
  prob: number;
  status: 'live' | 'finished' | 'pruned';
}

export interface BeamStep {
  /** How many hypotheses could survive this step (the beam shrinks as hypotheses finish). */
  slots: number;
  /** Every expansion scored at this step, best first. */
  candidates: BeamCandidate[];
}

export interface ScoredHypothesis extends Hypothesis {
  score: number;
}

export interface BeamResult {
  steps: BeamStep[];
  finished: ScoredHypothesis[];
  best?: ScoredHypothesis;
  /** Number of candidate expansions scored: the cost of the search. */
  scored: number;
}

/** Length-normalised score: log P divided by length^alpha (length counts the end token). */
export function lengthNormalised(h: Hypothesis, alpha: number): number {
  return h.logp / Math.pow(h.tokens.length, alpha);
}

/**
 * Textbook beam search. Each step expands every live hypothesis by every next token and keeps the
 * best by total log-probability. A kept hypothesis that ends with EOS is finished and gives up its
 * slot, so the beam shrinks until `width` hypotheses have finished. The winner is the finished
 * hypothesis with the best length-normalised score. Width 1 is greedy decoding.
 */
export function beamSearch(next: NextTokenFn, width: number, maxLen: number, alpha = 0): BeamResult {
  let live: Hypothesis[] = [{ tokens: [], logp: 0 }];
  const finished: Hypothesis[] = [];
  const steps: BeamStep[] = [];
  let scored = 0;
  for (let t = 0; t < maxLen && live.length > 0; t++) {
    const slots = width - finished.length;
    if (slots <= 0) break;
    const candidates: BeamCandidate[] = [];
    for (const h of live) {
      for (const [token, p] of next(h.tokens)) {
        if (p > 0) candidates.push({ tokens: [...h.tokens, token], logp: h.logp + Math.log(p), prob: p, status: 'pruned' });
      }
    }
    scored += candidates.length;
    candidates.sort((a, b) => b.logp - a.logp);
    live = [];
    for (const c of candidates.slice(0, slots)) {
      if (c.tokens[c.tokens.length - 1] === EOS) {
        c.status = 'finished';
        finished.push(c);
      } else {
        c.status = 'live';
        live.push(c);
      }
    }
    steps.push({ slots, candidates });
  }
  const scoredFinished = finished.map((h) => ({ tokens: h.tokens, logp: h.logp, score: lengthNormalised(h, alpha) }));
  let best: ScoredHypothesis | undefined;
  for (const h of scoredFinished) if (!best || h.score > best.score) best = h;
  return { steps, finished: scoredFinished, best, scored };
}

/** The best-scoring complete sequence of at most `maxLen` tokens, by trying every one. */
export function exhaustiveBest(next: NextTokenFn, maxLen: number, alpha = 0): ScoredHypothesis | undefined {
  let best: ScoredHypothesis | undefined;
  const visit = (tokens: string[], logp: number) => {
    if (tokens.length > 0 && tokens[tokens.length - 1] === EOS) {
      const score = lengthNormalised({ tokens, logp }, alpha);
      if (!best || score > best.score) best = { tokens, logp, score };
      return;
    }
    if (tokens.length >= maxLen) return;
    for (const [token, p] of next(tokens)) if (p > 0) visit([...tokens, token], logp + Math.log(p));
  };
  visit([], 0);
  return best;
}

/** A toy language model given as a table from prefix (tokens joined by spaces) to next-token probabilities. */
export function tableModel(table: Readonly<Record<string, readonly (readonly [string, number])[]>>): NextTokenFn {
  return (prefix) => table[prefix.join(' ')] ?? [];
}

/**
 * A toy translation model for «le chat noir dort» (reference: "the black cat sleeps"). Its numbers
 * are chosen so that greedy decoding drops a word, a beam of 2 finds the reference, wider beams
 * find the empty translation (which, as in real translation models, is the single most likely
 * output), length normalisation repairs that, and too much of it favours a longer phrasing.
 */
export const TRANSLATION_TABLE: Record<string, [string, number][]> = {
  '': [['the', 0.55], ['a', 0.2], [EOS, 0.13], ['black', 0.12]],
  the: [['cat', 0.42], ['black', 0.4], ['dark', 0.1], [EOS, 0.08]],
  'the cat': [['sleeps', 0.4], ['is', 0.3], ['black', 0.25], [EOS, 0.05]],
  'the cat sleeps': [[EOS, 0.95], ['soundly', 0.05]],
  'the cat sleeps soundly': [[EOS, 1]],
  'the cat is': [['sleeping', 0.9], ['black', 0.1]],
  'the cat is sleeping': [[EOS, 1]],
  'the cat is black': [[EOS, 1]],
  'the cat black': [['sleeps', 0.7], [EOS, 0.3]],
  'the cat black sleeps': [[EOS, 1]],
  'the black': [['cat', 0.92], [EOS, 0.04], ['sleeps', 0.04]],
  'the black sleeps': [[EOS, 1]],
  'the black cat': [['sleeps', 0.57], ['is', 0.36], [EOS, 0.07]],
  'the black cat sleeps': [[EOS, 0.95], ['soundly', 0.05]],
  'the black cat sleeps soundly': [[EOS, 1]],
  'the black cat is': [['sleeping', 0.9], [EOS, 0.1]],
  'the black cat is sleeping': [[EOS, 0.95], ['soundly', 0.05]],
  'the black cat is sleeping soundly': [[EOS, 1]],
  'the dark': [['cat', 0.9], [EOS, 0.1]],
  'the dark cat': [['sleeps', 0.8], [EOS, 0.2]],
  'the dark cat sleeps': [[EOS, 1]],
  a: [['black', 0.7], ['cat', 0.25], [EOS, 0.05]],
  'a black': [['cat', 0.92], [EOS, 0.08]],
  'a black cat': [['sleeps', 0.62], ['is', 0.3], [EOS, 0.08]],
  'a black cat sleeps': [[EOS, 1]],
  'a black cat is': [['sleeping', 1]],
  'a black cat is sleeping': [[EOS, 1]],
  'a cat': [['sleeps', 0.7], [EOS, 0.3]],
  'a cat sleeps': [[EOS, 1]],
  black: [['cat', 0.8], [EOS, 0.2]],
  'black cat': [['sleeps', 0.75], [EOS, 0.25]],
  'black cat sleeps': [[EOS, 1]],
};
