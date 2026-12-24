import { describe, expect, it } from 'vitest';
import { average, bestOfN, ceiling, coverage, credits, questionRates, simulate, tally, voteCredit, type Setup } from '@/lib/ml/testtime';
import { Random } from '@/lib/random';

const NS = [1, 4, 16, 256];
const setup = (over: Partial<Setup> = {}): Setup => ({ verifier: { accepts: 0.9, fooled: 0.05 }, common: 0.5, repeated: false, ...over });
const run = (p: number, s: Setup, mixed = false) => simulate(questionRates(p, mixed, 2000, new Random(7)), s, NS, new Random(11));

describe('sampling many answers', () => {
  it('matches the lesson: 30% at 4 samples, 60% at 16, and a ceiling of two thirds', () => {
    const v = { accepts: 0.9, fooled: 0.05 };
    expect(bestOfN(0.1, v, 1)).toBeCloseTo(0.1, 12);
    expect(bestOfN(0.1, v, 4)).toBeCloseTo(0.3, 2);
    expect(bestOfN(0.1, v, 16)).toBeCloseTo(0.6, 2);
    expect(bestOfN(0.1, v, 5000)).toBeCloseTo(ceiling(0.1, v), 10);
    expect(ceiling(0.1, v)).toBeCloseTo(2 / 3, 12);
    expect(bestOfN(0.3, { accepts: 1, fooled: 0 }, 6)).toBeCloseTo(coverage(0.3, 6), 12);
  });

  it('simulates best of N as the formula says', () => {
    const s = setup();
    const { best } = run(0.3, s);
    NS.forEach((n, i) => expect(Math.abs(best[i] - bestOfN(0.3, s.verifier, n))).toBeLessThan(0.03));
  });

  it('voting settles on whatever the model says most often', () => {
    // At 30%, the right answer (30%) loses to the common mistake (35%). At 40%, it beats it (30%).
    const low = run(0.3, setup()).vote;
    const high = run(0.4, setup()).vote;
    expect(low[3]).toBeLessThan(low[0] - 0.08);
    expect(high[3]).toBeGreaterThan(0.95);
  });

  it('voting among passing answers beats random mistakes but not repeated ones', () => {
    const random = run(0.3, setup());
    const repeated = run(0.3, setup({ repeated: true }));
    expect(random.both[3]).toBeGreaterThan(0.99);
    expect(random.best[3]).toBeLessThan(0.91);
    // With one fixed verdict per answer, the right answer is rejected for good on a tenth of the questions.
    expect(repeated.both[3]).toBeLessThan(0.91);
    expect(repeated.both[3]).toBeGreaterThan(0.84);
  });

  it('splits ties and falls back to every sample when nothing passes', () => {
    expect(voteCredit([2, 2, 1, 0, 0, 0])).toBe(0.5);
    expect(voteCredit([1, 2, 0, 0, 0, 0])).toBe(0);
    const none = tally([0, 0, 1].map((answer) => ({ answer, passed: false })));
    expect(credits(none)).toEqual({ vote: 1, best: 2 / 3, both: 1 });
    const some = tally([{ answer: 0, passed: false }, { answer: 0, passed: false }, { answer: 1, passed: true }]);
    expect(credits(some)).toEqual({ vote: 1, best: 0, both: 0 });
  });

  it('mixed questions keep their average, but coverage then grows far more slowly', () => {
    const same = questionRates(0.3, false, 4000, new Random(1));
    const mixed = questionRates(0.3, true, 4000, new Random(1));
    expect(average(mixed, (p) => p)).toBeCloseTo(0.3, 1);
    expect(average(same, (p) => coverage(p, 64))).toBeGreaterThan(0.999);
    expect(average(mixed, (p) => coverage(p, 64))).toBeLessThan(0.9);
  });
});
