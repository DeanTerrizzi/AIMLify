import { describe, expect, test } from 'vitest';
import { DRAFT_MIX, START, WORDS, acceptance, expectedTokens, makeLanguage, meanAcceptance, residual, speculativeRound, speedup, targetRows, trustDraftRound, type Language } from '../src/lib/ml/speculative';
import { Random } from '../src/lib/random';

const sum = (xs: ArrayLike<number>) => Array.from(xs).reduce((a, b) => a + b, 0);

/** Next-word frequencies after `after`, over a long stream of rounds. */
function nextWordCounts(after: number, rounds: number, round: (prev: number) => number[]) {
  const counts = new Float64Array(WORDS.length);
  let prev = START;
  for (let r = 0; r < rounds; r++) {
    const out = round(prev);
    let ctx = prev;
    for (const w of out) {
      if (ctx === after) counts[w] += 1;
      ctx = w;
    }
    prev = out[out.length - 1];
  }
  const n = sum(counts);
  return counts.map((c) => c / n);
}

const tv = (a: ArrayLike<number>, b: ArrayLike<number>) => 0.5 * Array.from(a).reduce((s, v, i) => s + Math.abs(v - b[i]), 0);

describe('speculative sampling', () => {
  test('the target and draft rows are distributions, and the draft is positive everywhere', () => {
    const lang = makeLanguage(DRAFT_MIX.okay, new Random(1));
    for (let i = 0; i < WORDS.length; i++) {
      expect(sum(lang.p[i])).toBeCloseTo(1, 12);
      expect(sum(lang.q[i])).toBeCloseTo(1, 12);
      expect(Math.min(...lang.q[i])).toBeGreaterThan(0);
    }
  });

  test('acceptance is the overlap of the two distributions, and the residual is a distribution', () => {
    const p = [0.5, 0.3, 0.2, 0];
    const q = [0.25, 0.25, 0.25, 0.25];
    expect(acceptance(p, q)).toBeCloseTo(0.25 + 0.25 + 0.2, 12);
    expect(Array.from(residual(p, q))).toEqual([0.25 / 0.3, 0.05 / 0.3, 0, 0].map((v) => expect.closeTo(v, 12)));
  });

  test('better drafts are accepted more often', () => {
    const rate = (mix: number) => meanAcceptance(makeLanguage(mix, new Random(2)));
    expect(rate(DRAFT_MIX.good)).toBeGreaterThan(rate(DRAFT_MIX.okay));
    expect(rate(DRAFT_MIX.okay)).toBeGreaterThan(rate(DRAFT_MIX.poor));
    expect(rate(0)).toBeCloseTo(1, 12);
  });

  test('the output follows the target exactly, while trusting the draft does not', () => {
    const lang = makeLanguage(DRAFT_MIX.okay, new Random(1));
    const the = WORDS.indexOf('the');
    const rng = new Random(7);
    const spec = nextWordCounts(the, 30000, (prev) => speculativeRound(lang, prev, 4, rng).emitted);
    const naive = nextWordCounts(the, 30000, (prev) => trustDraftRound(lang, prev, 4, rng));
    expect(tv(spec, lang.p[the])).toBeLessThan(0.015);
    expect(tv(naive, lang.p[the])).toBeGreaterThan(0.25);
    expect(tv(naive, lang.q[the])).toBeLessThan(0.015);
  });

  test('each round emits between 1 and k + 1 words, and accepted drafts come first', () => {
    const lang = makeLanguage(DRAFT_MIX.good, new Random(3));
    const rng = new Random(4);
    let prev = START;
    for (let r = 0; r < 2000; r++) {
      const round = speculativeRound(lang, prev, 3, rng);
      expect(round.emitted.length).toBe(round.accepted + 1);
      expect(round.emitted.slice(0, round.accepted)).toEqual(round.drafted.slice(0, round.accepted));
      expect((round.bonus === null) !== (round.replacement === null)).toBe(true);
      prev = round.emitted[round.emitted.length - 1];
    }
  });

  test('words per target pass match (1 − α^(k+1)) / (1 − α) when α is the same everywhere', () => {
    const row = targetRows()[WORDS.indexOf('the')];
    const draft = row.map((v) => 0.5 * v + 0.5 / WORDS.length);
    const lang: Language = { p: WORDS.map(() => row), q: WORDS.map(() => draft) };
    const alpha = acceptance(row, draft);
    const rng = new Random(9);
    for (const k of [1, 3, 6]) {
      let words = 0;
      for (let r = 0; r < 40000; r++) words += speculativeRound(lang, 0, k, rng).emitted.length;
      expect(words / 40000).toBeCloseTo(expectedTokens(alpha, k), 1);
    }
  });

  test('a good, cheap draft speeds decoding up; a poor, costly one slows it down', () => {
    const good = meanAcceptance(makeLanguage(DRAFT_MIX.good, new Random(2)));
    const poor = meanAcceptance(makeLanguage(DRAFT_MIX.poor, new Random(2)));
    expect(speedup(good, 4, 0.05)).toBeGreaterThan(2.5);
    expect(speedup(poor, 4, 0.5)).toBeLessThan(1);
    expect(expectedTokens(1, 4)).toBe(5);
  });
});
