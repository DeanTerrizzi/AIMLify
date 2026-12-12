import { describe, expect, it } from 'vitest';
import { beamSearch, EOS, exhaustiveBest, lengthNormalised, tableModel, TRANSLATION_TABLE } from '@/lib/ml/language';

const model = tableModel(TRANSLATION_TABLE);
const words = (tokens?: string[]) => (tokens ?? []).filter((t) => t !== EOS).join(' ');

describe('beam search', () => {
  it('uses a well-formed toy model', () => {
    for (const [prefix, dist] of Object.entries(TRANSLATION_TABLE)) {
      expect(dist.reduce((s, [, p]) => s + p, 0)).toBeCloseTo(1, 9);
      for (const [token] of dist) {
        if (token !== EOS) expect(TRANSLATION_TABLE[prefix ? `${prefix} ${token}` : token], `${prefix} + ${token}`).toBeDefined();
      }
    }
  });

  it('is greedy decoding at width 1', () => {
    const r = beamSearch(model, 1, 8);
    expect(words(r.best?.tokens)).toBe('the cat sleeps');
    expect(r.steps.every((s) => s.candidates.filter((c) => c.status !== 'pruned').length === 1)).toBe(true);
  });

  it('finds the reference with a beam of 2, and the empty output with wider beams', () => {
    expect(words(beamSearch(model, 2, 8).best?.tokens)).toBe('the black cat sleeps');
    for (const width of [3, 4, 5]) expect(beamSearch(model, width, 8).best?.tokens).toEqual([EOS]);
    expect(exhaustiveBest(model, 8)?.tokens).toEqual([EOS]);
  });

  it('repairs the length bias with normalisation, and overdoes it with too much', () => {
    for (const width of [2, 3, 4, 5]) expect(words(beamSearch(model, width, 8, 0.8).best?.tokens)).toBe('the black cat sleeps');
    expect(words(beamSearch(model, 5, 8, 1.5).best?.tokens)).toBe('the black cat is sleeping');
    expect(words(exhaustiveBest(model, 8, 1)?.tokens)).toBe('the black cat sleeps');
  });

  it('shrinks the beam as hypotheses finish and counts the work', () => {
    const r = beamSearch(model, 3, 8);
    expect(r.steps.map((s) => s.slots)).toEqual([3, 2, 2, 2, 1]);
    expect(r.finished).toHaveLength(3);
    expect(r.scored).toBe(r.steps.reduce((s, step) => s + step.candidates.length, 0));
    const sorted = r.steps.every((s) => s.candidates.every((c, i) => i === 0 || s.candidates[i - 1].logp >= c.logp));
    expect(sorted).toBe(true);
  });

  it('scores by log-probability over length to the power alpha', () => {
    const h = { tokens: ['a', 'b', 'c', EOS], logp: -2 };
    expect(lengthNormalised(h, 0)).toBe(-2);
    expect(lengthNormalised(h, 1)).toBe(-0.5);
    expect(lengthNormalised(h, 0.5)).toBeCloseTo(-1, 12);
  });

  it('discards hypotheses that never finish within the length limit', () => {
    expect(beamSearch(model, 3, 2).best?.tokens).toEqual([EOS]);
    expect(beamSearch(model, 2, 2).best).toBeUndefined();
  });
});
