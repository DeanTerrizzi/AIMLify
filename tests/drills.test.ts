import { describe, expect, it } from 'vitest';
import { convOut, frac, gauntletQuestion, napkinCorrect, napkinQuestion, parseShape, sameShape, shapeQuestion, showShape } from '../src/lib/drills';
import { DIAGNOSES, makeShift } from '../src/lib/doctor';
import { evaluate, tryEvaluate } from '../src/lib/expr';
import { Random } from '../src/lib/random';

describe('typed answers', () => {
  it('reads a decimal comma when it cannot be a thousands separator', () => {
    for (const comma of [false, true]) {
      expect(tryEvaluate('0,25', comma)).toBe(0.25);
      expect(tryEvaluate('0,125', comma)).toBe(0.125);
      expect(tryEvaluate('7,5 * 2', comma)).toBe(15);
      expect(tryEvaluate('1,250,000', comma)).toBe(1250000);
      expect(tryEvaluate('1,000.5', comma)).toBe(1000.5);
      expect(tryEvaluate('1/4', comma)).toBe(0.25);
      expect(tryEvaluate('4.2e22', comma)).toBe(4.2e22);
      expect(tryEvaluate('4.2*', comma)).toBeNull();
      expect(tryEvaluate('', comma)).toBeNull();
    }
    expect(tryEvaluate('1,250', false)).toBe(1250);
    expect(tryEvaluate('1,250', true)).toBe(1.25);
    expect(tryEvaluate('6 * 1,250', false)).toBe(7500);
  });
});

describe('Metrics & Probability Gauntlet', () => {
  it('generates finite answers whose fraction displays evaluate to the answer', () => {
    const rng = new Random(1);
    for (let i = 0; i < 3000; i++) {
      const q = gauntletQuestion(rng, i % 20);
      expect(Number.isFinite(q.answer), q.text).toBe(true);
      expect(q.text.length).toBeGreaterThan(10);
      if (/^-?\d+(\/\d+)?$/.test(q.display)) expect(evaluate(q.display), q.text).toBeCloseTo(q.answer, 9);
      // Displays like "1/2 ≈ 0.5" or "ln 4 ≈ 1.386" must agree with the answer to the shown precision.
      const approx = q.display.match(/≈\s*(-?[\d.]+)/);
      if (approx) expect(Math.abs(parseFloat(approx[1]) - q.answer), q.text).toBeLessThan(0.001);
    }
  });

  it('reduces fractions', () => {
    expect(frac(6, 36)).toBe('1/6');
    expect(frac(10, 5)).toBe('2');
  });
});

describe('Tensor Shape Sprint', () => {
  it('every answer is a list of positive integers', () => {
    const rng = new Random(2);
    for (let i = 0; i < 2000; i++) {
      const q = shapeQuestion(rng);
      expect(q.code.length).toBeGreaterThan(0);
      for (const d of q.answer) expect(Number.isInteger(d) && d > 0, q.code.join('; ')).toBe(true);
    }
  });

  it('parses the ways people write shapes', () => {
    expect(parseShape('32, 10')).toEqual([32, 10]);
    expect(parseShape('(8, 12, 64, 64)')).toEqual([8, 12, 64, 64]);
    expect(parseShape('[4,1,256]')).toEqual([4, 1, 256]);
    expect(parseShape('torch.Size([2, 3])')).toEqual([2, 3]);
    expect(parseShape('16 x 10')).toEqual([16, 10]);
    expect(parseShape('()')).toEqual([]);
    expect(parseShape('scalar')).toEqual([]);
    expect(parseShape('torch.Size([])')).toEqual([]);
    expect(parseShape('hello')).toBeNull();
    expect(parseShape('')).toBeNull();
    expect(showShape([])).toBe('()');
    expect(showShape([5])).toBe('(5,)');
    expect(sameShape(parseShape(showShape([3, 4]))!, [3, 4])).toBe(true);
  });

  it('uses the standard convolution output formula', () => {
    expect(convOut(32, 3, 1, 1)).toBe(32);
    expect(convOut(224, 7, 2, 3)).toBe(112);
    expect(convOut(28, 3, 1, 0)).toBe(26);
  });
});

describe('Napkin Math Sprint', () => {
  it('generates positive, finite reference answers with units', () => {
    const rng = new Random(3);
    for (let i = 0; i < 2000; i++) {
      const q = napkinQuestion(rng, i % 2 === 0);
      expect(q.answer > 0 && Number.isFinite(q.answer), q.text).toBe(true);
      expect(q.unit.length, q.text).toBeGreaterThan(0);
      expect(q.explanation.length, q.text).toBeGreaterThan(10);
    }
  });

  it('accepts estimates within 25%', () => {
    expect(napkinCorrect(14, 14)).toBe(true);
    expect(napkinCorrect(17, 14)).toBe(true);
    expect(napkinCorrect(20, 14)).toBe(false);
    expect(napkinCorrect(NaN, 14)).toBe(false);
  });
});

describe('Training Run Doctor', () => {
  it('builds shifts of well-formed cases with four distinct options including the answer', () => {
    const rng = new Random(4);
    for (let s = 0; s < 30; s++) {
      const shift = makeShift(rng, 8);
      expect(shift.length).toBe(8);
      expect(new Set(shift.map((c) => c.diagnosis)).size).toBe(8);
      for (const c of shift) {
        expect(c.options.length).toBe(4);
        expect(new Set(c.options).size).toBe(4);
        expect(c.options).toContain(c.diagnosis);
        expect(c.train.length).toBeGreaterThan(10);
        expect(c.train.every(Number.isFinite)).toBe(true);
        if (c.val) expect(c.val.every(Number.isFinite)).toBe(true);
        expect(DIAGNOSES[c.diagnosis].fix.length).toBeGreaterThan(20);
      }
    }
  });

  it('draws the telltale shapes: overfitting turns up, broken labels sit at chance', () => {
    const rng = new Random(5);
    const shift = makeShift(rng, 10);
    const over = shift.find((c) => c.diagnosis === 'overfitting')!;
    const v = over.val!;
    const minIdx = v.indexOf(Math.min(...v));
    expect(v[v.length - 1]).toBeGreaterThan(v[minIdx] * 1.3);
    expect(over.train[over.train.length - 1]).toBeLessThan(over.train[0] * 0.2);
    const broken = shift.find((c) => c.diagnosis === 'broken-labels')!;
    const tail = broken.train.slice(-20);
    expect(Math.max(...tail) - Math.min(...tail)).toBeLessThan(broken.train[0] * 0.1);
  });
});
