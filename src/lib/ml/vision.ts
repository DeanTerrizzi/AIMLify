/**
 * Helpers for the vision labs: box overlap, non-maximum suppression and detection matching, and a tiny
 * contrastive learner (a linear encoder onto the unit circle) trained with InfoNCE or with positives only.
 */
import { Random } from '@/lib/random';

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

const area = (b: Box) => Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);

/** Intersection over union of two boxes (0 when they don't overlap). */
export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = area(a) + area(b) - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy NMS: indices of the kept boxes, highest score first (ties keep the earlier box). */
export function nms(boxes: readonly Box[], scores: readonly number[], threshold: number): number[] {
  const order = boxes.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
  const keep: number[] = [];
  for (const i of order) if (keep.every((j) => iou(boxes[i], boxes[j]) <= threshold)) keep.push(i);
  return keep;
}

export type DetectionOutcome = 'hit' | 'duplicate' | 'false-alarm';

/**
 * Scores kept detections (given highest score first) against the true boxes, as AP does: each detection
 * claims the unclaimed true box it overlaps most, if that IoU reaches `threshold`. A detection whose best
 * match is already claimed is a duplicate; one that overlaps no true box enough is a false alarm.
 */
export function matchDetections(detections: readonly Box[], truth: readonly Box[], threshold = 0.5): { outcomes: DetectionOutcome[]; missed: number } {
  const claimed = new Set<number>();
  const outcomes = detections.map((d): DetectionOutcome => {
    let best = -1;
    let bestIou = threshold;
    let overlapsAny = false;
    truth.forEach((t, j) => {
      const v = iou(d, t);
      if (v >= threshold) overlapsAny = true;
      if (!claimed.has(j) && v >= bestIou) {
        best = j;
        bestIou = v;
      }
    });
    if (best >= 0) {
      claimed.add(best);
      return 'hit';
    }
    return overlapsAny ? 'duplicate' : 'false-alarm';
  });
  return { outcomes, missed: truth.length - claimed.size };
}

/* ------------------------------ Contrastive learning ------------------------------ */

export type ContrastiveObjective = 'infonce' | 'positives';

/** A linear encoder with a bias, u = W v + b, whose output is normalised onto the unit circle. */
export interface Encoder {
  W: number[][]; // 2 × d
  b: [number, number];
}

export function makeEncoder(d: number, r: Random): Encoder {
  return { W: [0, 1].map(() => Array.from({ length: d }, () => r.normal(0, 0.5))), b: [r.normal(0, 0.1), r.normal(0, 0.1)] };
}

function project(enc: Encoder, v: readonly number[]): [number, number] {
  let u0 = enc.b[0];
  let u1 = enc.b[1];
  for (let k = 0; k < v.length; k++) {
    u0 += enc.W[0][k] * v[k];
    u1 += enc.W[1][k] * v[k];
  }
  return [u0, u1];
}

/** The unit-length embedding of an input. */
export function embed(enc: Encoder, v: readonly number[]): [number, number] {
  const [u0, u1] = project(enc, v);
  const n = Math.hypot(u0, u1) || 1e-12;
  return [u0 / n, u1 / n];
}

/**
 * Loss and its gradient with respect to each unit embedding. Views 0..n-1 pair with n..2n-1.
 * InfoNCE: a softmax over every other view, at temperature tau. Positives only: minus the mean cosine
 * similarity of each view with its partner, which nothing stops from collapsing.
 */
export function contrastiveLoss(z: ReadonlyArray<readonly [number, number]>, objective: ContrastiveObjective, tau: number): { loss: number; grad: [number, number][] } {
  const m = z.length;
  const n = m / 2;
  const grad: [number, number][] = z.map(() => [0, 0]);
  let loss = 0;
  for (let a = 0; a < m; a++) {
    const p = a < n ? a + n : a - n;
    if (objective === 'positives') {
      loss -= (z[a][0] * z[p][0] + z[a][1] * z[p][1]) / m;
      grad[a][0] -= z[p][0] / m;
      grad[a][1] -= z[p][1] / m;
      grad[p][0] -= z[a][0] / m;
      grad[p][1] -= z[a][1] / m;
      continue;
    }
    const logits = z.map((zk, k) => (k === a ? -Infinity : (z[a][0] * zk[0] + z[a][1] * zk[1]) / tau));
    const max = Math.max(...logits);
    const ex = logits.map((l) => Math.exp(l - max));
    const sum = ex.reduce((s, e) => s + e, 0);
    loss += (-(logits[p] - max) + Math.log(sum)) / m;
    for (let k = 0; k < m; k++) {
      if (k === a) continue;
      const coef = (ex[k] / sum - (k === p ? 1 : 0)) / (tau * m);
      grad[a][0] += coef * z[k][0];
      grad[a][1] += coef * z[k][1];
      grad[k][0] += coef * z[a][0];
      grad[k][1] += coef * z[a][1];
    }
  }
  return { loss, grad };
}

/**
 * One training step on a batch of base inputs: make two noisy views of each, embed them, and move the
 * encoder down the gradient (clipped to unit norm). Weight decay shrinks W, not the bias, a little every
 * step, as in real training: without negatives nothing holds W up, so the outputs collapse onto the bias.
 * Returns the batch loss.
 */
export function contrastiveStep(
  enc: Encoder,
  inputs: ReadonlyArray<readonly number[]>,
  opts: { objective: ContrastiveObjective; tau: number; noise: number; lr: number; r: Random; weightDecay?: number },
): number {
  const views = [...inputs, ...inputs].map((x) => x.map((v) => v + opts.r.normal(0, opts.noise)));
  const us = views.map((v) => project(enc, v));
  const zs = us.map(([u0, u1]) => {
    const n = Math.hypot(u0, u1) || 1e-12;
    return [u0 / n, u1 / n] as [number, number];
  });
  const { loss, grad } = contrastiveLoss(zs, opts.objective, opts.tau);
  const d = inputs[0]?.length ?? 0;
  const gW = [new Array<number>(d).fill(0), new Array<number>(d).fill(0)];
  const gb = [0, 0];
  views.forEach((v, i) => {
    const [z0, z1] = zs[i];
    const norm = Math.hypot(us[i][0], us[i][1]) || 1e-12;
    // Back through the normalisation: remove the radial part of the gradient and divide by the length.
    const along = grad[i][0] * z0 + grad[i][1] * z1;
    const g0 = (grad[i][0] - along * z0) / norm;
    const g1 = (grad[i][1] - along * z1) / norm;
    gb[0] += g0;
    gb[1] += g1;
    for (let k = 0; k < d; k++) {
      gW[0][k] += g0 * v[k];
      gW[1][k] += g1 * v[k];
    }
  });
  const total = Math.hypot(...gW[0], ...gW[1], ...gb);
  const scale = total > 1 ? opts.lr / total : opts.lr;
  const shrink = 1 - opts.lr * (opts.weightDecay ?? 0.03);
  for (let k = 0; k < d; k++) {
    enc.W[0][k] = shrink * enc.W[0][k] - scale * gW[0][k];
    enc.W[1][k] = shrink * enc.W[1][k] - scale * gW[1][k];
  }
  enc.b[0] -= scale * gb[0];
  enc.b[1] -= scale * gb[1];
  return loss;
}

/** Angle in degrees between two unit vectors. */
export function angleBetween(a: readonly [number, number], b: readonly [number, number]): number {
  return (Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1]))) * 180) / Math.PI;
}
