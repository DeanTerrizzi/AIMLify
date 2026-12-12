import { describe, expect, test } from 'vitest';
import { FOUND_COSINE, L1_STRENGTHS, SAE_DEFAULTS, createSAE, featureMatch, featuresPerInput, saeEncode, saeGradient, saeStep, sampleToy, toyFeatures, type SAE, type SAEConfig } from '../src/lib/ml/sae';
import { Random } from '../src/lib/random';

const cfg = (over: Partial<SAEConfig> = {}): SAEConfig => ({ method: 'l1', l1: SAE_DEFAULTS.l1, k: 1, lr: SAE_DEFAULTS.lr, ...over });

function train(K: number, p: number, m: number, c: SAEConfig, seed: number) {
  const data = sampleToy(K, 400, p, new Random(seed * 11 + K));
  const sae = createSAE(m, new Random(seed));
  for (let s = 0; s < 1500; s++) saeStep(sae, data, c);
  const stats = saeStep(sae, data, c, false);
  const found = featureMatch(sae, data.features, stats.freq).filter((x) => x > FOUND_COSINE).length;
  return { sae, data, stats, found };
}

describe('toy superposition data', () => {
  test('features are evenly spaced unit vectors', () => {
    const f = toyFeatures(5);
    for (const [x, y] of f) expect(Math.hypot(x, y)).toBeCloseTo(1, 12);
    const dot = f[0][0] * f[1][0] + f[0][1] * f[1][1];
    expect(dot).toBeCloseTo(Math.cos((2 * Math.PI) / 5), 12);
  });

  test('features switch on independently, and every input holds at least one', () => {
    const data = sampleToy(5, 20000, 0.05, new Random(3));
    expect(data.active.every((a) => a.length > 0)).toBe(true);
    // Given at least one success, the expected count is Kp / (1 − (1 − p)^K).
    expect(featuresPerInput(data)).toBeCloseTo((5 * 0.05) / (1 - 0.95 ** 5), 1);
  });
});

describe('sparse autoencoder', () => {
  test('gradients match finite differences', () => {
    const data = sampleToy(5, 60, 0.3, new Random(1));
    for (const method of ['none', 'l1', 'topk'] as const) {
      const sae = createSAE(4, new Random(2));
      for (let s = 0; s < 30; s++) saeStep(sae, data, cfg({ method, k: 2 }));
      const c = cfg({ method, k: 2 });
      const { grad } = saeGradient(sae, data, c);
      const blocks: [keyof SAE, number][] = [
        ['we', 0],
        ['be', 2 * sae.m],
        ['wd', 3 * sae.m],
        ['bd', 5 * sae.m],
      ];
      for (const [name, off] of blocks) {
        const arr = sae[name] as Float64Array;
        for (let i = 0; i < arr.length; i++) {
          const keep = arr[i];
          const h = 1e-6;
          arr[i] = keep + h;
          const up = saeGradient(sae, data, c, false).stats.loss;
          arr[i] = keep - h;
          const down = saeGradient(sae, data, c, false).stats.loss;
          arr[i] = keep;
          expect(grad[off + i]).toBeCloseTo((up - down) / (2 * h), 4);
        }
      }
    }
  });

  test('top-k keeps at most k latents', () => {
    const sae = createSAE(8, new Random(4));
    const f = saeEncode(sae, 0.6, -0.2, { method: 'topk', k: 2 });
    expect(f.filter((v) => v > 0).length).toBeLessThanOrEqual(2);
  });

  test('an L1 penalty recovers the true features, with shrinkage', () => {
    let allFound = 0;
    for (const seed of [1, 2, 3, 4, 5]) {
      const { found, stats } = train(5, 0.05, 8, cfg(), seed);
      if (found === 5) allFound += 1;
      expect(stats.explained).toBeGreaterThan(0.9);
      expect(stats.shrinkage).toBeLessThan(0.9);
    }
    expect(allFound).toBeGreaterThanOrEqual(4);
    for (const seed of [1, 2, 3]) expect(train(5, 0.05, 8, cfg({ l1: L1_STRENGTHS.strong }), seed).found).toBe(5);
  }, 30000);

  test('the lab starts from a seed that shows the typical outcome', () => {
    expect(train(5, 0.05, 8, cfg(), 2).found).toBe(5);
  }, 30000);

  test('without a sparsity penalty, reconstruction is perfect but the directions are not the features', () => {
    for (const seed of [1, 2, 3]) {
      const { found, stats } = train(5, 0.05, 8, cfg({ method: 'none' }), seed);
      expect(stats.explained).toBeGreaterThan(0.99);
      expect(found).toBeLessThan(5);
    }
  }, 30000);

  test('a stronger penalty shrinks reconstructions more', () => {
    const weak = train(5, 0.05, 8, cfg({ l1: L1_STRENGTHS.weak }), 1).stats;
    const strong = train(5, 0.05, 8, cfg({ l1: L1_STRENGTHS.strong }), 1).stats;
    expect(strong.shrinkage).toBeLessThan(weak.shrinkage - 0.2);
    expect(strong.explained).toBeLessThan(weak.explained);
  }, 30000);

  test('top-1 avoids shrinkage, and with spare latents finds the features while many die', () => {
    let allFound = 0;
    for (const seed of [1, 2, 3, 4, 5]) {
      const { found, stats } = train(5, 0.05, 16, cfg({ method: 'topk', k: 1 }), seed);
      if (found === 5) allFound += 1;
      expect(Math.abs(stats.shrinkage - 1)).toBeLessThan(0.05);
      expect(stats.l0).toBeLessThanOrEqual(1);
      expect(stats.freq.filter((f) => f === 0).length).toBeGreaterThanOrEqual(5);
    }
    expect(allFound).toBeGreaterThanOrEqual(4);
  }, 30000);
});
