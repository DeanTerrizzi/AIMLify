import { describe, expect, it } from 'vitest';
import { COLOURS, CONCEPT_COUNT, HELD_OUT, SHAPES, TRAINED, captionOf, captionScores, clipStep, colourOf, makeClip, makeWorld, matchingLoss, shapeOf, similarities, takeAlbum, takePicture, zeroShot, type ClipConfig, type ClipLoss } from '@/lib/ml/clip';
import { Random } from '@/lib/random';

const over = (accuracy: number[], concepts: readonly number[]) => concepts.reduce((s, c) => s + accuracy[c], 0) / concepts.length;

function train(cfg: Partial<ClipConfig>, steps: number, seed = 10, scale = 1 / 0.07) {
  const world = makeWorld(new Random(seed + 100));
  const album = takeAlbum(world, 25, new Random(seed + 200));
  const model = makeClip(new Random(seed + 500), scale);
  const r = new Random(seed + 600);
  const losses: number[] = [];
  for (let i = 0; i < steps; i++) losses.push(clipStep(model, world, { loss: 'softmax', batch: 8, mismatched: 0, learnScale: true, lr: 0.01, ...cfg }, r));
  const accuracy = zeroShot(model, album);
  return { world, model, losses, seen: over(accuracy, TRAINED), fresh: over(accuracy, HELD_OUT) };
}

describe('image–text matching', () => {
  it('holds out each colour and each shape exactly once', () => {
    expect(HELD_OUT.map(colourOf).sort()).toEqual([0, 1, 2, 3]);
    expect(HELD_OUT.map(shapeOf).sort()).toEqual([0, 1, 2, 3]);
    expect(TRAINED.length + HELD_OUT.length).toBe(CONCEPT_COUNT);
    expect(new Set(Array.from({ length: CONCEPT_COUNT }, (_, c) => captionOf(c))).size).toBe(COLOURS.length * SHAPES.length);
  });

  it('has the right gradients', () => {
    const r = new Random(3);
    const sim = Array.from({ length: 5 }, () => Array.from({ length: 5 }, () => r.uniform(-1, 1)));
    const h = 1e-6;
    for (const loss of ['softmax', 'sigmoid'] as ClipLoss[]) {
      const bias = loss === 'sigmoid' ? -2 : 0;
      const at = matchingLoss(sim, loss, 6, bias);
      for (let i = 0; i < 5; i++)
        for (let j = 0; j < 5; j++) {
          const nudged = (d: number) => matchingLoss(sim.map((row, a) => row.map((v, b) => (a === i && b === j ? v + d : v))), loss, 6, bias).loss;
          expect(at.dSim[i][j]).toBeCloseTo((nudged(h) - nudged(-h)) / (2 * h), 6);
        }
      expect(at.dLogScale).toBeCloseTo((matchingLoss(sim, loss, 6 * Math.exp(h), bias).loss - matchingLoss(sim, loss, 6 * Math.exp(-h), bias).loss) / (2 * h), 6);
      if (loss === 'sigmoid') expect(at.dBias).toBeCloseTo((matchingLoss(sim, loss, 6, bias + h).loss - matchingLoss(sim, loss, 6, bias - h).loss) / (2 * h), 6);
    }
  });

  it('starts from ln N when every caption looks alike, and a scale of 1 keeps even perfect embeddings far from zero', () => {
    const flat = Array.from({ length: 8 }, () => new Array<number>(8).fill(0.3));
    expect(matchingLoss(flat, 'softmax', 14).loss).toBeCloseTo(Math.log(8), 10);
    // Eight unit vectors can't be further apart than a cosine of −1/7 each.
    const best = Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => (i === j ? 1 : -1 / 7)));
    const floor = matchingLoss(best, 'softmax', 1).loss;
    expect(floor).toBeCloseTo(1.173, 3);
    const stuck = train({ learnScale: false }, 500, 10, 1);
    const late = stuck.losses.slice(-100).reduce((s, l) => s + l, 0) / 100;
    expect(late).toBeGreaterThan(floor);
    expect(late).toBeLessThan(1.4);
    expect(stuck.seen).toBeGreaterThan(0.97);
  });

  it('learns to name pictures, including combinations it never saw', () => {
    const world = makeWorld(new Random(110));
    const untrained = zeroShot(makeClip(new Random(510)), takeAlbum(world, 25, new Random(210)));
    expect(over(untrained, TRAINED)).toBeLessThan(0.35);
    const run = train({}, 600);
    expect(run.seen).toBeGreaterThan(0.97);
    expect(run.fresh).toBeGreaterThan(0.8);
    const captions = [0, 1, 2, 4];
    const pictures = captions.map((c) => takePicture(run.world, c, new Random(c)));
    const sims = similarities(run.model, pictures, captions);
    sims.forEach((row, i) => expect(row.indexOf(Math.max(...row))).toBe(i));
    const scores = captionScores(run.model, 'softmax', pictures[0], captions);
    expect(scores.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 10);
  });

  it('learns more from bigger batches, and lowers the scale when captions are unreliable', () => {
    const seeds = [10, 11, 12];
    const average = (f: (seed: number) => number) => seeds.reduce((s, x) => s + f(x), 0) / seeds.length;
    expect(average((s) => train({ batch: 12 }, 300, s).seen)).toBeGreaterThan(average((s) => train({ batch: 2 }, 300, s).seen) + 0.1);
    const clean = train({}, 600);
    const noisy = train({ mismatched: 0.3 }, 600);
    expect(noisy.model.logScale).toBeLessThan(clean.model.logScale - 0.4);
    expect(noisy.seen).toBeGreaterThan(0.8);
  });
});
