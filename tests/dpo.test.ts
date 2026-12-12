import { describe, expect, test } from 'vitest';
import { createPolicy, dpoTask, optimalPolicy, preferenceLoss, preferenceStep, rewardAndKL, samplePairs, type DPOConfig, type Labels, type PreferenceLoss } from '../src/lib/ml/dpo';
import { Random } from '../src/lib/random';

function setup(seed: number, n: number, labels: Labels) {
  const task = dpoTask(new Random(seed));
  const pairs = samplePairs(task, n, labels, new Random(seed * 7 + 1));
  return { task, pairs, policy: createPolicy(task) };
}

function train(seed: number, n: number, labels: Labels, loss: PreferenceLoss, beta: number, checkpoints: number[]) {
  const { task, pairs, policy } = setup(seed, n, labels);
  const cfg: DPOConfig = { loss, beta, lr: 0.05 };
  let step = 0;
  return {
    task,
    stats: checkpoints.map((target) => {
      while (step < target) {
        preferenceStep(policy, task, pairs, cfg);
        step += 1;
      }
      return preferenceStep(policy, task, pairs, cfg, false);
    }),
  };
}

describe('DPO toy', () => {
  test('the policy starts at the reference', () => {
    const { task, pairs, policy } = setup(2, 300, 'noisy');
    const s = preferenceStep(policy, task, pairs, { loss: 'dpo', beta: 0.5, lr: 0.05 }, false);
    expect(s.kl).toBeCloseTo(0, 12);
    expect(s.chosenShift).toBeCloseTo(0, 12);
    expect(s.loss).toBeCloseTo(Math.log(2), 12);
  });

  test('labels follow the true rewards', () => {
    const { task, pairs } = setup(2, 3000, 'deterministic');
    expect(pairs.every(({ w, l }) => task.rewards[w] > task.rewards[l])).toBe(true);
    const noisy = setup(2, 3000, 'noisy');
    const right = noisy.pairs.filter(({ w, l }) => noisy.task.rewards[w] > noisy.task.rewards[l]).length / 3000;
    expect(right).toBeGreaterThan(0.6);
    expect(right).toBeLessThan(0.9);
  });

  test.each(['dpo', 'ipo'] as const)('the %s gradient matches finite differences', (loss) => {
    const { task, pairs, policy } = setup(3, 40, 'noisy');
    const rng = new Random(5);
    for (let k = 0; k < policy.logits.length; k++) policy.logits[k] += rng.normal(0, 0.5);
    const cfg: DPOConfig = { loss, beta: 0.5, lr: 0.05 };
    const { grad } = preferenceLoss(policy, task, pairs, cfg);
    const h = 1e-6;
    for (let k = 0; k < policy.logits.length; k++) {
      const keep = policy.logits[k];
      policy.logits[k] = keep + h;
      const up = preferenceLoss(policy, task, pairs, cfg).loss;
      policy.logits[k] = keep - h;
      const down = preferenceLoss(policy, task, pairs, cfg).loss;
      policy.logits[k] = keep;
      expect(grad[k]).toBeCloseTo((up - down) / (2 * h), 6);
    }
  });

  test('the ideal policy is sharper for smaller beta', () => {
    const task = dpoTask(new Random(2));
    const sharp = rewardAndKL(task, optimalPolicy(task, 0.2));
    const gentle = rewardAndKL(task, optimalPolicy(task, 1));
    expect(sharp.kl).toBeGreaterThan(gentle.kl);
    expect(sharp.expectedReward).toBeGreaterThan(gentle.expectedReward);
    expect(optimalPolicy(task, 0.5).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  test('with plenty of noisy data, DPO lands on the ideal policy', () => {
    for (const seed of [2, 3, 4, 5]) {
      const { task, stats } = train(seed, 3000, 'noisy', 'dpo', 0.5, [1000]);
      const star = rewardAndKL(task, optimalPolicy(task, 0.5));
      expect(Math.abs(stats[0].expectedReward - star.expectedReward)).toBeLessThan(0.1);
      expect(Math.abs(stats[0].kl - star.kl)).toBeLessThan(0.15);
      expect(stats[0].rankAccuracy).toBe(1);
    }
  });

  test('the default run (seed 2, 300 pairs) ends near the ideal policy, with chosen responses less likely too', () => {
    const { task, stats } = train(2, 300, 'noisy', 'dpo', 0.5, [1500]);
    const star = rewardAndKL(task, optimalPolicy(task, 0.5));
    expect(Math.abs(stats[0].kl - star.kl)).toBeLessThan(0.15);
    expect(stats[0].chosenShift).toBeLessThan(-0.3);
    expect(stats[0].rejectedShift).toBeLessThan(stats[0].chosenShift - 1);
  });

  test('with deterministic labels, DPO margins keep growing while IPO margins settle', () => {
    const dpo = train(2, 300, 'deterministic', 'dpo', 0.5, [1000, 3000]).stats;
    const ipo = train(2, 300, 'deterministic', 'ipo', 0.5, [1000, 3000]).stats;
    const margin = (s: (typeof dpo)[number]) => s.chosenShift - s.rejectedShift;
    expect(margin(dpo[1])).toBeGreaterThan(margin(dpo[0]) + 5);
    expect(dpo[1].loss).toBeLessThan(0.01);
    expect(Math.abs(margin(ipo[1]) - margin(ipo[0]))).toBeLessThan(1e-3);
    expect(margin(ipo[1])).toBeLessThan(1 / (2 * 0.5) + 0.5);
  });
});
