import { describe, expect, it } from 'vitest';
import { angleBetween, contrastiveLoss, contrastiveStep, embed, iou, makeEncoder, matchDetections, nms, type Box } from '../src/lib/ml/vision';
import { Random } from '../src/lib/random';

const box = (x1: number, y1: number, x2: number, y2: number): Box => ({ x1, y1, x2, y2 });

describe('boxes', () => {
  it('computes IoU', () => {
    expect(iou(box(0, 0, 2, 2), box(1, 1, 3, 3))).toBeCloseTo(1 / 7, 12);
    expect(iou(box(0, 0, 1, 1), box(1, 0, 2, 1))).toBe(0);
    expect(iou(box(0, 0, 3, 1), box(1, 0, 4, 1))).toBeCloseTo(0.5, 12);
  });

  it('suppresses overlapping boxes greedily by score', () => {
    const boxes = [box(0, 0, 10, 10), box(1, 1, 11, 11), box(20, 20, 30, 30), box(0, 0, 9, 10)];
    const scores = [0.9, 0.8, 0.7, 0.95];
    expect(nms(boxes, scores, 0.5)).toEqual([3, 2]);
    expect(nms(boxes, scores, 0.7)).toEqual([3, 1, 2]);
  });

  it('labels detections as hits, duplicates and false alarms', () => {
    const truth = [box(0, 0, 10, 10), box(50, 50, 60, 60)];
    const dets = [box(0, 0, 10, 10), box(1, 0, 10, 10), box(30, 30, 35, 35)];
    expect(matchDetections(dets, truth)).toEqual({ outcomes: ['hit', 'duplicate', 'false-alarm'], missed: 1 });
  });
});

describe('contrastive learner', () => {
  it('has the right InfoNCE gradient', () => {
    const r = new Random(3);
    const z = Array.from({ length: 8 }, () => [r.normal(), r.normal()] as [number, number]);
    for (const objective of ['infonce', 'positives'] as const) {
      const { grad } = contrastiveLoss(z, objective, 0.3);
      const h = 1e-6;
      for (let i = 0; i < z.length; i++)
        for (let k = 0; k < 2; k++) {
          const up = z.map((v) => [...v] as [number, number]);
          const down = z.map((v) => [...v] as [number, number]);
          up[i][k] += h;
          down[i][k] -= h;
          const numeric = (contrastiveLoss(up, objective, 0.3).loss - contrastiveLoss(down, objective, 0.3).loss) / (2 * h);
          expect(grad[i][k]).toBeCloseTo(numeric, 5);
        }
    }
  });

  it('gives log(2n - 1) when collapsed', () => {
    const z = Array.from({ length: 10 }, () => [1, 0] as [number, number]);
    expect(contrastiveLoss(z, 'infonce', 0.5).loss).toBeCloseTo(Math.log(9), 10);
  });

  /** Mean angle between the clean embeddings of different images after training on each objective in turn. */
  function trainedSpread(schedule: Array<['infonce' | 'positives', number]>, seed: number): number {
    const r = new Random(seed);
    const inputs = Array.from({ length: 6 }, () => Array.from({ length: 6 }, () => r.normal()));
    const enc = makeEncoder(6, r);
    for (const [objective, steps] of schedule) for (let step = 0; step < steps; step++) contrastiveStep(enc, inputs, { objective, tau: 0.2, noise: 0.8, lr: 0.3, r });
    const zs = inputs.map((x) => embed(enc, x));
    let total = 0;
    let pairs = 0;
    for (let i = 0; i < zs.length; i++)
      for (let j = i + 1; j < zs.length; j++) {
        total += angleBetween(zs[i], zs[j]);
        pairs++;
      }
    return total / pairs;
  }

  it('spreads images out with InfoNCE and collapses them with positives only', () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      expect(trainedSpread([['infonce', 600]], seed)).toBeGreaterThan(45);
      expect(trainedSpread([['positives', 600]], seed)).toBeLessThan(5);
      // Switching a trained encoder to positives only collapses it within a few hundred steps.
      expect(trainedSpread([['infonce', 600], ['positives', 300]], seed)).toBeLessThan(5);
    }
  });
});
