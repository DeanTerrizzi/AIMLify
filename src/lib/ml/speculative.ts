/**
 * Speculative sampling on a tiny language. The target model is a bigram model over
 * a dozen words; the draft model mixes it with its own random mistakes. A round
 * drafts k words, verifies them all with one target pass, and emits between 1 and
 * k + 1 words whose distribution is exactly the target's.
 */
import { Random } from '@/lib/random';

export const WORDS = ['the', 'a', 'small', 'big', 'cat', 'dog', 'bird', 'fish', 'sees', 'likes', 'and', '.'] as const;
export type Word = (typeof WORDS)[number];
export const START = WORDS.indexOf('.');

const GRAMMAR: Partial<Record<Word, Partial<Record<Word, number>>>> = {
  the: { small: 0.2, big: 0.15, cat: 0.2, dog: 0.2, bird: 0.15, fish: 0.1 },
  a: { small: 0.25, big: 0.2, cat: 0.15, dog: 0.15, bird: 0.15, fish: 0.1 },
  small: { cat: 0.35, dog: 0.25, bird: 0.25, fish: 0.15 },
  big: { cat: 0.2, dog: 0.4, bird: 0.15, fish: 0.25 },
  cat: { sees: 0.35, likes: 0.35, and: 0.1, '.': 0.2 },
  dog: { sees: 0.3, likes: 0.4, and: 0.1, '.': 0.2 },
  bird: { sees: 0.4, likes: 0.2, and: 0.15, '.': 0.25 },
  fish: { sees: 0.2, likes: 0.3, and: 0.2, '.': 0.3 },
  sees: { the: 0.6, a: 0.4 },
  likes: { the: 0.5, a: 0.5 },
  and: { the: 0.6, a: 0.4 },
  '.': { the: 0.7, a: 0.3 },
};

/** How much of the draft model is its own mistakes, for each quality setting. */
export const DRAFT_MIX = { good: 0.2, okay: 0.45, poor: 0.75 } as const;
export type DraftQuality = keyof typeof DRAFT_MIX;

export interface Language {
  /** Target next-word distributions, one row per previous word. */
  p: Float64Array[];
  /** Draft next-word distributions; positive everywhere. */
  q: Float64Array[];
}

export interface Round {
  drafted: number[];
  /** How many drafted words were accepted, from the start. */
  accepted: number;
  /** The replacement drawn from the residual after a rejection, if any. */
  replacement: number | null;
  /** The extra word drawn from the target when every draft was accepted. */
  bonus: number | null;
  /** Everything this round adds to the text. */
  emitted: number[];
}

export function targetRows(): Float64Array[] {
  return WORDS.map((w) => {
    const row = new Float64Array(WORDS.length);
    const next = GRAMMAR[w] ?? {};
    for (const [word, prob] of Object.entries(next)) row[WORDS.indexOf(word as Word)] = prob;
    return row;
  });
}

/** The draft is (1 − mix)·target + mix·(its own random distribution), drawn from a flat Dirichlet. */
export function makeLanguage(mix: number, rng: Random): Language {
  const p = targetRows();
  const q = p.map((row) => {
    const noise = row.map(() => rng.gamma(1));
    const total = noise.reduce((a, b) => a + b, 0);
    return row.map((v, j) => (1 - mix) * v + (mix * noise[j]) / total);
  });
  return { p, q };
}

/** The chance a drafted word is accepted in one context: Σ min(p, q). */
export function acceptance(p: ArrayLike<number>, q: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += Math.min(p[i], q[i]);
  return s;
}

/** max(0, p − q), normalised. */
export function residual(p: ArrayLike<number>, q: ArrayLike<number>): Float64Array {
  const r = new Float64Array(p.length);
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    r[i] = Math.max(0, p[i] - q[i]);
    total += r[i];
  }
  if (total > 0) for (let i = 0; i < r.length; i++) r[i] /= total;
  return r;
}

export function sample(dist: ArrayLike<number>, rng: Random): number {
  let u = rng.next();
  for (let i = 0; i < dist.length; i++) {
    u -= dist[i];
    if (u < 0) return i;
  }
  for (let i = dist.length - 1; i >= 0; i--) if (dist[i] > 0) return i;
  return dist.length - 1;
}

/** The target chain's long-run word frequencies, by power iteration. */
export function stationary(p: Float64Array[]): Float64Array {
  let pi: Float64Array = new Float64Array(p.length).fill(1 / p.length);
  for (let it = 0; it < 500; it++) {
    const next = new Float64Array(p.length);
    for (let i = 0; i < p.length; i++) for (let j = 0; j < p.length; j++) next[j] += pi[i] * p[i][j];
    pi = next;
  }
  return pi;
}

/** The average acceptance rate over the contexts the target actually visits. */
export function meanAcceptance(lang: Language): number {
  const pi = stationary(lang.p);
  return lang.p.reduce((s, row, i) => s + pi[i] * acceptance(row, lang.q[i]), 0);
}

/** One round of speculative sampling after the word `prev`. */
export function speculativeRound(lang: Language, prev: number, k: number, rng: Random): Round {
  const drafted: number[] = [];
  let ctx = prev;
  for (let i = 0; i < k; i++) {
    ctx = sample(lang.q[ctx], rng);
    drafted.push(ctx);
  }
  const emitted: number[] = [];
  ctx = prev;
  for (let i = 0; i < k; i++) {
    const x = drafted[i];
    const p = lang.p[ctx][x];
    const q = lang.q[ctx][x];
    if (rng.next() < Math.min(1, p / q)) {
      emitted.push(x);
      ctx = x;
    } else {
      const replacement = sample(residual(lang.p[ctx], lang.q[ctx]), rng);
      emitted.push(replacement);
      return { drafted, accepted: i, replacement, bonus: null, emitted };
    }
  }
  const bonus = sample(lang.p[ctx], rng);
  emitted.push(bonus);
  return { drafted, accepted: k, replacement: null, bonus, emitted };
}

/** The tempting shortcut: keep every drafted word. Fast, but it samples from the draft. */
export function trustDraftRound(lang: Language, prev: number, k: number, rng: Random): number[] {
  const out: number[] = [];
  let ctx = prev;
  for (let i = 0; i < k; i++) {
    ctx = sample(lang.q[ctx], rng);
    out.push(ctx);
  }
  return out;
}

/** Expected words per target pass when each draft is accepted with probability α: (1 − α^(k+1)) / (1 − α). */
export function expectedTokens(alpha: number, k: number): number {
  return alpha >= 1 ? k + 1 : (1 - alpha ** (k + 1)) / (1 - alpha);
}

/** Speed-up over plain decoding when a draft step costs `cost` target passes. */
export function speedup(alpha: number, k: number, cost: number): number {
  return expectedTokens(alpha, k) / (k * cost + 1);
}
