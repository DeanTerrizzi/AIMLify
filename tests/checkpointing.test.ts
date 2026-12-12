import { describe, expect, it } from 'vitest';
import { bestInterval, trainingStep } from '@/lib/ml/checkpointing';

describe('activation checkpointing', () => {
  it('keeps every activation without checkpointing', () => {
    const s = trainingStep(16, null);
    expect(s.peak).toBe(17);
    expect(s.time).toBe(16 + 2 * 16);
    expect(s.recomputed).toBe(0);
    expect(s.checkpoints).toBe(0);
  });

  it('runs every layer forward once and backward once, in order', () => {
    const s = trainingStep(12, 4);
    const forward = s.ops.filter((o) => o.kind === 'forward').map((o) => o.layer);
    const backward = s.ops.filter((o) => o.kind === 'backward').map((o) => o.layer);
    expect(forward).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(backward).toEqual(Array.from({ length: 12 }, (_, i) => 12 - i));
    s.ops.forEach((o, i) => {
      if (i) expect(o.start).toBe(s.ops[i - 1].end);
    });
  });

  it('makes sure each backward pass finds its input in memory', () => {
    for (const every of [null, 1, 2, 3, 4, 5, 7, 16]) {
      const s = trainingStep(16, every);
      for (const op of s.ops.filter((o) => o.kind === 'backward')) {
        const input = s.lives.find((l) => l.index === op.layer - 1 && l.from <= op.start && l.to >= op.end);
        expect(input, `every ${every}, layer ${op.layer}`).toBeDefined();
      }
    }
  });

  it('is the same as no checkpointing at k = 1 and k = L', () => {
    const none = trainingStep(10, null);
    for (const k of [1, 10]) {
      const s = trainingStep(10, k);
      expect(s.peak).toBe(none.peak);
      expect(s.time).toBe(none.time);
    }
  });

  it('cuts peak memory to about 2√L for one extra forward pass at most', () => {
    for (const L of [16, 25, 32]) {
      const k = bestInterval(L);
      const s = trainingStep(L, k);
      expect(Math.abs(k - Math.sqrt(L))).toBeLessThanOrEqual(2);
      expect(s.peak).toBeLessThanOrEqual(2 * Math.sqrt(L) + 2);
      expect(s.recomputed).toBeLessThan(L);
      expect(s.time).toBeLessThan(4 * L);
    }
    const s = trainingStep(16, 4);
    expect(s.peak).toBe(8);
    expect(s.recomputed).toBe(9);
  });
});
