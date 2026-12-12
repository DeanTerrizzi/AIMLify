import { describe, expect, it } from 'vitest';
import { alsFactorise, makeRatings, predictRating, rmseOn, splitRatings } from '@/lib/ml/recsys';
import { Random } from '@/lib/random';

describe('matrix factorisation', () => {
  it('makes 1-to-5 ratings and disjoint train and test masks', () => {
    const d = makeRatings(30, 20, new Random(1));
    expect(d.ratings.flat().every((r) => Number.isInteger(r) && r >= 1 && r <= 5)).toBe(true);
    expect(d.genre.slice(0, 4)).toEqual([0, 1, 2, 3]);
    const s = splitRatings(30, 20, 0.5, new Random(2));
    expect(s.train.flat().some((x, j) => x && s.test.flat()[j])).toBe(false);
    const known = s.train.flat().filter(Boolean).length + s.test.flat().filter(Boolean).length;
    expect(known / 600).toBeGreaterThan(0.4);
    expect(known / 600).toBeLessThan(0.6);
  });

  it('recovers held-out ratings far better than the mean when the rank and penalty fit', () => {
    let better = 0;
    for (let seed = 1; seed <= 5; seed++) {
      const d = makeRatings(30, 20, new Random(seed));
      const s = splitRatings(30, 20, 0.5, new Random(seed + 10));
      const m = alsFactorise(d.ratings, s, 2, 1, 15, new Random(seed + 20));
      const last = m.history[m.history.length - 1];
      if (last.test < 0.75 * m.baseline) better++;
      expect(last.train).toBeLessThan(m.history[0].train);
      expect(rmseOn(d.ratings, s.test, (u, i) => predictRating(m, u, i))).toBeCloseTo(last.test, 12);
    }
    expect(better).toBeGreaterThanOrEqual(4);
  });

  it('overfits sparse data without regularisation', () => {
    let gap = 0;
    for (let seed = 1; seed <= 5; seed++) {
      const d = makeRatings(30, 20, new Random(seed));
      const s = splitRatings(30, 20, 0.3, new Random(seed + 10));
      const loose = alsFactorise(d.ratings, s, 5, 0.01, 15, new Random(seed + 20)).history.at(-1)!;
      const tuned = alsFactorise(d.ratings, s, 2, 1, 15, new Random(seed + 20)).history.at(-1)!;
      expect(loose.train).toBeLessThan(tuned.train);
      gap += loose.test - tuned.test;
    }
    expect(gap / 5).toBeGreaterThan(0.2);
  });

  it('shrinks everything towards the mean with a huge penalty', () => {
    const d = makeRatings(30, 20, new Random(3));
    const s = splitRatings(30, 20, 0.5, new Random(4));
    const m = alsFactorise(d.ratings, s, 2, 1e4, 10, new Random(5));
    expect(m.history.at(-1)!.test).toBeCloseTo(m.baseline, 2);
  });
});
