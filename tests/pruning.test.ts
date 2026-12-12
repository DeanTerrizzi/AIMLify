import { describe, expect, it } from 'vitest';
import { createMLP } from '@/lib/ml/neural';
import {
  CURVE_LEVELS,
  accuracy,
  applyMasks,
  deadNeurons,
  denseMacs,
  fineTune,
  keptShare,
  magnitudeMasks,
  neuronMasks,
  packedMacs,
  prune,
  pruningTask,
  trainAdam,
  twoFourMasks,
} from '@/lib/ml/pruning';
import { Random } from '@/lib/random';

const net = createMLP([2, 16, 16, 1], 'relu', new Random(5));
const total = 2 * 16 + 16 * 16 + 16;

describe('pruning masks', () => {
  it('magnitude pruning removes the requested share, smallest weights first', () => {
    const masks = magnitudeMasks(net, 0.6);
    const kept: number[] = [];
    const removed: number[] = [];
    net.W.forEach((w, l) => w.forEach((v, k) => (masks[l][k] ? kept : removed).push(Math.abs(v))));
    expect(removed.length).toBe(Math.round(0.6 * total));
    expect(Math.max(...removed)).toBeLessThanOrEqual(Math.min(...kept));
  });

  it('2:4 keeps the two largest of every four inputs, and leaves the 2-input layer dense', () => {
    const masks = twoFourMasks(net);
    expect([...masks[0]].every((m) => m === 1)).toBe(true);
    for (const l of [1, 2]) {
      for (let g = 0; g < net.W[l].length; g += 4) {
        const group = [0, 1, 2, 3].map((i) => ({ m: masks[l][g + i], w: Math.abs(net.W[l][g + i]) }));
        expect(group.filter((x) => x.m).length).toBe(2);
        const keptMin = Math.min(...group.filter((x) => x.m).map((x) => x.w));
        const goneMax = Math.max(...group.filter((x) => !x.m).map((x) => x.w));
        expect(goneMax).toBeLessThanOrEqual(keptMin);
      }
    }
    expect(keptShare(masks)).toBeCloseTo((32 + 128 + 8) / total, 10);
  });

  it('removing neurons takes out whole rows and columns, and always leaves one', () => {
    const { masks, removed } = neuronMasks(net, 0.5);
    expect(removed.map((r) => r.filter(Boolean).length)).toEqual([8, 8]);
    expect(deadNeurons(net.sizes, masks)).toEqual(removed);
    expect(packedMacs(net.sizes, removed)).toBe(2 * 8 + 8 * 8 + 8);
    const all = neuronMasks(net, 1);
    expect(all.removed.map((r) => r.filter((d) => !d).length)).toEqual([1, 1]);
  });

  it('counts the dense cost', () => {
    expect(denseMacs([2, 16, 16, 1])).toBe(total);
    expect(packedMacs([2, 16, 16, 1], [new Array(16).fill(false), new Array(16).fill(false)])).toBe(total);
  });

  it('applies masks without touching the original network', () => {
    const masks = magnitudeMasks(net, 0.5);
    const pruned = applyMasks(net, masks);
    expect(pruned.W[1].filter((v) => v === 0).length).toBeGreaterThan(0);
    expect(net.W[1].every((v) => v !== 0)).toBe(true);
  });
});

describe('training with masks', () => {
  const task = pruningTask('moons', 11);

  it('trains a dense network that solves moons', () => {
    expect(task.denseAccuracy).toBeGreaterThan(0.9);
    expect(accuracy(task.dense, task.test)).toBe(task.denseAccuracy);
  });

  it('keeps removed weights at zero while fine-tuning', () => {
    const { masks } = prune(task.dense, 'magnitude', 0.8);
    const tuned = trainAdam(applyMasks(task.dense, masks), task.train, 20, 0.01, masks);
    tuned.W.forEach((w, l) => w.forEach((v, k) => masks[l][k] || expect(v).toBe(0)));
  });

  it('fine-tuning wins back accuracy lost to heavy pruning', () => {
    const { masks } = prune(task.dense, 'magnitude', 0.8);
    const pruned = applyMasks(task.dense, masks);
    const before = accuracy(pruned, task.test);
    const after = accuracy(fineTune(pruned, task.train, masks), task.test);
    expect(after).toBeGreaterThan(before + 0.2);
  });

  it('keeps the curve settings in range', () => {
    expect(Math.max(...CURVE_LEVELS.magnitude)).toBeLessThan(1);
    expect(CURVE_LEVELS.neurons.at(-1)).toBe(14 / 16);
  });
});
