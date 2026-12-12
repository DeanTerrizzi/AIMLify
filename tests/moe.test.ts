import { describe, expect, it } from 'vitest';
import { MOE_DEFAULTS, createMoE, expertCapacity, imbalance, moeGradient, moePredict, moeStep, moeTask, topExpert, type Balancing, type MoEConfig } from '../src/lib/ml/moe';
import { Random } from '../src/lib/random';

const cfg = (balancing: Balancing, topK = 1, capacity: number | null = null): MoEConfig => ({ ...MOE_DEFAULTS, topK, balancing, capacity });

function train(kind: 'moons' | 'spiral', E: number, c: MoEConfig, steps = 600, seed = 1) {
  const data = moeTask(kind, seed);
  const model = createMoE(E, new Random(seed * 7 + 1));
  for (let i = 0; i < steps; i++) moeStep(model, data, c);
  return { model, data, stats: moeStep(model, data, c, false) };
}

describe('mixture of experts', () => {
  it('matches finite differences, with and without the auxiliary loss', () => {
    const data = moeTask('moons', 4).slice(0, 60);
    for (const [balancing, topK, capacity] of [['none', 1, null], ['none', 2, null], ['aux', 2, null], ['none', 2, 1]] as const) {
      const model = createMoE(4, new Random(11));
      for (let i = 0; i < 20; i++) moeStep(model, data, cfg(balancing, topK, capacity));
      const c = cfg(balancing, topK, capacity);
      const { grad } = moeGradient(model, data, c);
      const rng = new Random(5);
      for (let t = 0; t < 25; t++) {
        const i = Math.floor(rng.uniform(0, model.theta.length));
        const keep = model.theta[i];
        const h = 1e-6;
        model.theta[i] = keep + h;
        const up = moeGradient(model, data, c).objective;
        model.theta[i] = keep - h;
        const down = moeGradient(model, data, c).objective;
        model.theta[i] = keep;
        expect(grad[i]).toBeCloseTo((up - down) / (2 * h), 5);
      }
    }
  });

  it('collapses onto a few experts without balancing', () => {
    const { stats } = train('moons', 4, cfg('none'));
    expect(imbalance(stats.loads)).toBeGreaterThan(3);
    expect(stats.loads.filter((l) => l < 0.02).length).toBeGreaterThanOrEqual(2);
  });

  it('spreads tokens with the auxiliary loss, and almost evenly with biases', () => {
    const aux = train('moons', 4, cfg('aux')).stats;
    const bias = train('moons', 4, cfg('bias')).stats;
    expect(imbalance(aux.loads)).toBeLessThan(1.8);
    expect(Math.min(...aux.loads)).toBeGreaterThan(0.05);
    expect(imbalance(bias.loads)).toBeLessThan(1.15);
  });

  it('drops tokens beyond capacity, and balancing recovers them', () => {
    expect(expertCapacity(300, 1, 4, 1)).toBe(75);
    expect(expertCapacity(300, 2, 8, 1.25)).toBe(93);
    expect(expertCapacity(300, 1, 4, null)).toBe(Infinity);
    const none = train('moons', 4, cfg('none', 1, 1)).stats;
    const bias = train('moons', 4, cfg('bias', 1, 1)).stats;
    expect(none.dropped).toBeGreaterThan(0.3);
    expect(none.accuracy).toBeLessThan(0.85);
    expect(bias.dropped).toBeLessThan(0.05);
    expect(bias.accuracy).toBeGreaterThan(0.95);
  });

  it('leaves the model unchanged when only evaluating', () => {
    const data = moeTask('moons', 2);
    const model = createMoE(4, new Random(3));
    const before = Float64Array.from(model.theta);
    const stats = moeStep(model, data, cfg('aux', 2), false);
    expect(Array.from(model.theta)).toEqual(Array.from(before));
    expect(stats.loads.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('predicts probabilities and picks a valid expert', () => {
    const { model } = train('moons', 8, cfg('bias', 2), 100);
    for (const [x, y] of [[0, 0], [0.9, -0.9], [-1, 1]]) {
      const p = moePredict(model, x, y, 2);
      expect(p).toBeGreaterThanOrEqual(0);
      expect(p).toBeLessThanOrEqual(1);
      const e = topExpert(model, x, y);
      expect(e).toBeGreaterThanOrEqual(0);
      expect(e).toBeLessThan(8);
    }
  });
});
