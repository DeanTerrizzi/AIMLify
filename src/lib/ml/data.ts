/** Synthetic datasets and evaluation metrics used by the labs. Small, dependency-free and unit-tested. */
import { Random } from '../random';

export interface Labeled {
  x: number;
  y: number;
  /** Class label, 0 or 1. */
  label: number;
}

export type Dataset2D = 'blobs' | 'circles' | 'moons' | 'xor' | 'spiral';

export const DATASET_LABELS: Record<Dataset2D, string> = {
  blobs: 'Two blobs',
  circles: 'Circles',
  moons: 'Moons',
  xor: 'XOR',
  spiral: 'Spiral',
};

/** Two-class datasets on roughly [-1, 1]². `noise` is the standard deviation of added jitter. */
export function makeDataset(kind: Dataset2D, n: number, noise: number, rng: Random): Labeled[] {
  const out: Labeled[] = [];
  for (let i = 0; i < n; i++) {
    const label = i % 2;
    let x = 0;
    let y = 0;
    if (kind === 'blobs') {
      x = (label ? 0.45 : -0.45) + rng.normal(0, 0.22);
      y = (label ? 0.35 : -0.35) + rng.normal(0, 0.22);
    } else if (kind === 'circles') {
      const r = label ? rng.uniform(0, 0.38) : rng.uniform(0.62, 0.95);
      const a = rng.uniform(0, 2 * Math.PI);
      x = r * Math.cos(a);
      y = r * Math.sin(a);
    } else if (kind === 'moons') {
      const a = rng.uniform(0, Math.PI);
      if (label === 0) {
        x = Math.cos(a) * 0.62 - 0.3;
        y = Math.sin(a) * 0.62 - 0.12;
      } else {
        x = 0.3 - Math.cos(a) * 0.62;
        y = 0.12 - Math.sin(a) * 0.62;
      }
    } else if (kind === 'xor') {
      x = rng.uniform(-0.95, 0.95);
      y = rng.uniform(-0.95, 0.95);
      if (Math.abs(x) < 0.08) x += Math.sign(x || 1) * 0.08;
      if (Math.abs(y) < 0.08) y += Math.sign(y || 1) * 0.08;
      out.push({ x: x + rng.normal(0, noise), y: y + rng.normal(0, noise), label: x * y > 0 ? 1 : 0 });
      continue;
    } else {
      const t = rng.uniform(0.15, 1);
      const a = t * 3.4 * Math.PI + label * Math.PI;
      x = t * Math.cos(a) * 0.95;
      y = t * Math.sin(a) * 0.95;
    }
    out.push({ x: x + rng.normal(0, noise), y: y + rng.normal(0, noise), label });
  }
  return out;
}

/** Split into train and test sets (deterministic given the rng). */
export function trainTestSplit<T>(items: readonly T[], testFraction: number, rng: Random): { train: T[]; test: T[] } {
  const shuffled = rng.shuffle(items);
  const nTest = Math.round(items.length * testFraction);
  return { test: shuffled.slice(0, nTest), train: shuffled.slice(nTest) };
}

/* --------------------------------- Metrics --------------------------------- */

export interface Confusion {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export function confusionAt(scores: readonly number[], labels: readonly number[], threshold: number): Confusion {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (let i = 0; i < scores.length; i++) {
    const pred = scores[i] >= threshold;
    if (pred && labels[i] === 1) c.tp++;
    else if (pred) c.fp++;
    else if (labels[i] === 1) c.fn++;
    else c.tn++;
  }
  return c;
}

export function metricsFrom(c: Confusion) {
  const precision = c.tp + c.fp ? c.tp / (c.tp + c.fp) : 1;
  const recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : 0;
  const fpr = c.fp + c.tn ? c.fp / (c.fp + c.tn) : 0;
  const accuracy = (c.tp + c.tn) / Math.max(1, c.tp + c.fp + c.fn + c.tn);
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { precision, recall, fpr, accuracy, f1 };
}

/** ROC curve points (fpr, tpr) from the highest threshold down, plus the area under it (ties averaged). */
export function rocCurve(scores: readonly number[], labels: readonly number[]): { fpr: number[]; tpr: number[]; auc: number } {
  const idx = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const P = labels.filter((l) => l === 1).length;
  const N = labels.length - P;
  const fpr = [0];
  const tpr = [0];
  let tp = 0;
  let fp = 0;
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k];
    if (labels[i] === 1) tp++;
    else fp++;
    // Emit a point only when the next score differs, so tied scores form one diagonal step.
    if (k === idx.length - 1 || scores[idx[k + 1]] !== scores[i]) {
      fpr.push(N ? fp / N : 0);
      tpr.push(P ? tp / P : 0);
    }
  }
  let auc = 0;
  for (let i = 1; i < fpr.length; i++) auc += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) * 0.5;
  return { fpr, tpr, auc };
}

/** Precision–recall curve points from the highest threshold down, plus average precision. */
export function prCurve(scores: readonly number[], labels: readonly number[]): { recall: number[]; precision: number[]; ap: number } {
  const idx = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const P = labels.filter((l) => l === 1).length;
  const recall: number[] = [];
  const precision: number[] = [];
  let tp = 0;
  let ap = 0;
  let prevR = 0;
  for (let k = 0; k < idx.length; k++) {
    if (labels[idx[k]] === 1) tp++;
    if (k === idx.length - 1 || scores[idx[k + 1]] !== scores[idx[k]]) {
      const r = P ? tp / P : 0;
      const p = tp / (k + 1);
      ap += (r - prevR) * p;
      prevR = r;
      recall.push(r);
      precision.push(p);
    }
  }
  return { recall, precision, ap };
}

/** Reliability diagram bins and expected calibration error (ECE). */
export function reliability(probs: readonly number[], labels: readonly number[], bins = 10) {
  const out = Array.from({ length: bins }, (_, i) => ({ lo: i / bins, hi: (i + 1) / bins, n: 0, conf: 0, acc: 0 }));
  for (let i = 0; i < probs.length; i++) {
    const b = Math.min(bins - 1, Math.floor(probs[i] * bins));
    out[b].n++;
    out[b].conf += probs[i];
    out[b].acc += labels[i];
  }
  let ece = 0;
  for (const b of out) {
    if (b.n) {
      b.conf /= b.n;
      b.acc /= b.n;
      ece += (b.n / probs.length) * Math.abs(b.acc - b.conf);
    }
  }
  return { bins: out, ece };
}

/** Population stability index between a reference and a current sample, on reference-quantile bins. */
export function psi(reference: readonly number[], current: readonly number[], bins = 10): number {
  const sorted = [...reference].sort((a, b) => a - b);
  const edges = Array.from({ length: bins - 1 }, (_, i) => sorted[Math.floor(((i + 1) * sorted.length) / bins)]);
  const frac = (xs: readonly number[]) => {
    const c = new Array(bins).fill(0);
    for (const x of xs) {
      let b = 0;
      while (b < edges.length && x >= edges[b]) b++;
      c[b]++;
    }
    return c.map((v) => Math.max(v / xs.length, 1e-4));
  };
  const r = frac(reference);
  const c = frac(current);
  let s = 0;
  for (let i = 0; i < bins; i++) s += (c[i] - r[i]) * Math.log(c[i] / r[i]);
  return s;
}

/** Two-sample Kolmogorov–Smirnov statistic: the largest gap between the empirical CDFs. */
export function ksStatistic(a: readonly number[], b: readonly number[]): number {
  const x = [...a].sort((p, q) => p - q);
  const y = [...b].sort((p, q) => p - q);
  let i = 0;
  let j = 0;
  let d = 0;
  while (i < x.length && j < y.length) {
    const v = Math.min(x[i], y[j]);
    while (i < x.length && x[i] <= v) i++;
    while (j < y.length && y[j] <= v) j++;
    d = Math.max(d, Math.abs(i / x.length - j / y.length));
  }
  return d;
}

export function logLoss(probs: readonly number[], labels: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Math.min(1 - 1e-12, Math.max(1e-12, probs[i]));
    s -= labels[i] ? Math.log(p) : Math.log(1 - p);
  }
  return s / Math.max(1, probs.length);
}
