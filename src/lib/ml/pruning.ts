import { makeDataset, trainTestSplit, type Dataset2D, type Labeled } from './data';
import { cloneMLP, createMLP, forward, type MLP } from './neural';
import { Random } from '../random';

/*
 * Pruning a small classifier, for the pruning lab: train a dense network, remove weights by one of three
 * methods, and optionally fine-tune what is left with the removed weights held at zero.
 */

export type PruneMethod = 'magnitude' | 'two-four' | 'neurons';

export const PRUNE_SIZES = [2, 16, 16, 1];

/** One mask per weight matrix: 1 keeps a weight, 0 removes it. */
export type Masks = Uint8Array[];

export function fullMasks(net: MLP): Masks {
  return net.W.map((w) => new Uint8Array(w.length).fill(1));
}

/** Global magnitude pruning: remove the given share of all weights, smallest magnitudes first. Biases stay. */
export function magnitudeMasks(net: MLP, sparsity: number): Masks {
  const masks = fullMasks(net);
  const all: { l: number; k: number; m: number }[] = [];
  net.W.forEach((w, l) => w.forEach((v, k) => all.push({ l, k, m: Math.abs(v) })));
  all.sort((a, b) => a.m - b.m);
  const remove = Math.round(sparsity * all.length);
  for (let i = 0; i < remove; i++) masks[all[i].l][all[i].k] = 0;
  return masks;
}

/**
 * 2:4 sparsity: in every group of 4 consecutive inputs to a neuron, keep the 2 largest weights. Layers whose
 * input size isn't a multiple of 4 (here, the first) stay dense, as they would on real hardware.
 */
export function twoFourMasks(net: MLP): Masks {
  const masks = fullMasks(net);
  net.W.forEach((w, l) => {
    const nin = net.sizes[l];
    if (nin % 4) return;
    for (let start = 0; start < w.length; start += 4) {
      const group = [0, 1, 2, 3].sort((a, b) => Math.abs(w[start + a]) - Math.abs(w[start + b]));
      masks[l][start + group[0]] = 0;
      masks[l][start + group[1]] = 0;
    }
  });
  return masks;
}

/** The hidden neurons removed by structured pruning, per hidden layer, lowest score first. */
export function neuronScores(net: MLP): number[][] {
  const scores: number[][] = [];
  for (let h = 1; h < net.sizes.length - 1; h++) {
    const nin = net.sizes[h - 1];
    const nout = net.sizes[h + 1];
    const size = net.sizes[h];
    const row: number[] = [];
    for (let i = 0; i < size; i++) {
      let inSq = 0;
      for (let j = 0; j < nin; j++) inSq += net.W[h - 1][i * nin + j] ** 2;
      let outSq = 0;
      for (let o = 0; o < nout; o++) outSq += net.W[h][o * size + i] ** 2;
      row.push(Math.sqrt(inSq * outSq));
    }
    scores.push(row);
  }
  return scores;
}

/** Structured pruning: remove the given share of each hidden layer's neurons, weakest first. */
export function neuronMasks(net: MLP, share: number): { masks: Masks; removed: boolean[][] } {
  const masks = fullMasks(net);
  const scores = neuronScores(net);
  const removed = scores.map((row) => {
    const order = row.map((s, i) => [s, i] as const).sort((a, b) => a[0] - b[0]);
    const cut = Math.min(row.length - 1, Math.round(share * row.length));
    const out = new Array<boolean>(row.length).fill(false);
    for (let r = 0; r < cut; r++) out[order[r][1]] = true;
    return out;
  });
  removed.forEach((gone, idx) => {
    const h = idx + 1;
    const nin = net.sizes[h - 1];
    const size = net.sizes[h];
    const nout = net.sizes[h + 1];
    gone.forEach((g, i) => {
      if (!g) return;
      for (let j = 0; j < nin; j++) masks[h - 1][i * nin + j] = 0;
      for (let o = 0; o < nout; o++) masks[h][o * size + i] = 0;
    });
  });
  return { masks, removed };
}

export function applyMasks(net: MLP, masks: Masks): MLP {
  const out = cloneMLP(net);
  out.W.forEach((w, l) => w.forEach((_, k) => (w[k] *= masks[l][k])));
  return out;
}

export function keptShare(masks: Masks): number {
  let kept = 0;
  let total = 0;
  for (const m of masks) {
    total += m.length;
    for (const v of m) kept += v;
  }
  return kept / total;
}

export function accuracy(net: MLP, data: readonly Labeled[]): number {
  let right = 0;
  for (const d of data) {
    const { a } = forward(net, [d.x, d.y]);
    if ((a[a.length - 1][0] >= 0 ? 1 : 0) === d.label) right++;
  }
  return right / Math.max(1, data.length);
}

/**
 * Full-batch Adam on binary cross-entropy, with optional decoupled weight decay. With masks, removed weights are
 * held at zero throughout. Buffers are allocated once, so a few hundred steps stay quick on a phone.
 */
export function trainAdam(start: MLP, data: readonly Labeled[], steps: number, lr: number, masks: Masks | null = null, decay = 0): MLP {
  const net = cloneMLP(start);
  const sizes = net.sizes;
  const L = sizes.length - 1;
  const tanh = net.act === 'tanh';
  const a = sizes.map((s) => new Float64Array(s));
  const delta = sizes.map((s) => new Float64Array(s));
  const gW = net.W.map((w) => new Float64Array(w.length));
  const gb = net.b.map((b) => new Float64Array(b.length));
  const mW = net.W.map((w) => new Float64Array(w.length));
  const vW = net.W.map((w) => new Float64Array(w.length));
  const mb = net.b.map((b) => new Float64Array(b.length));
  const vb = net.b.map((b) => new Float64Array(b.length));
  const b1 = 0.9;
  const b2 = 0.999;
  const n = Math.max(1, data.length);
  for (let step = 1; step <= steps; step++) {
    for (let l = 0; l < L; l++) {
      gW[l].fill(0);
      gb[l].fill(0);
    }
    for (const d of data) {
      a[0][0] = d.x;
      a[0][1] = d.y;
      for (let l = 0; l < L; l++) {
        const nin = sizes[l];
        const W = net.W[l];
        const B = net.b[l];
        const prev = a[l];
        const out = a[l + 1];
        const last = l === L - 1;
        for (let i = 0; i < sizes[l + 1]; i++) {
          let s = B[i];
          const row = i * nin;
          for (let j = 0; j < nin; j++) s += W[row + j] * prev[j];
          out[i] = last ? s : tanh ? Math.tanh(s) : s > 0 ? s : 0;
        }
      }
      delta[L][0] = 1 / (1 + Math.exp(-a[L][0])) - d.label;
      for (let l = L - 1; l >= 0; l--) {
        const nin = sizes[l];
        const nout = sizes[l + 1];
        const W = net.W[l];
        const prev = a[l];
        const dOut = delta[l + 1];
        for (let i = 0; i < nout; i++) {
          const di = dOut[i];
          if (di === 0) continue;
          gb[l][i] += di;
          const row = i * nin;
          for (let j = 0; j < nin; j++) gW[l][row + j] += di * prev[j];
        }
        if (l > 0) {
          const dIn = delta[l];
          for (let j = 0; j < nin; j++) {
            let s = 0;
            for (let i = 0; i < nout; i++) s += W[i * nin + j] * dOut[i];
            const h = prev[j];
            dIn[j] = s * (tanh ? 1 - h * h : h > 0 ? 1 : 0);
          }
        }
      }
    }
    const c1 = 1 - b1 ** step;
    const c2 = 1 - b2 ** step;
    for (let l = 0; l < L; l++) {
      const W = net.W[l];
      const mask = masks?.[l];
      for (let k = 0; k < W.length; k++) {
        if (mask && !mask[k]) {
          W[k] = 0;
          continue;
        }
        const g = gW[l][k] / n;
        mW[l][k] = b1 * mW[l][k] + (1 - b1) * g;
        vW[l][k] = b2 * vW[l][k] + (1 - b2) * g * g;
        W[k] -= (lr * (mW[l][k] / c1)) / (Math.sqrt(vW[l][k] / c2) + 1e-8) + lr * decay * W[k];
      }
      const B = net.b[l];
      for (let k = 0; k < B.length; k++) {
        const g = gb[l][k] / n;
        mb[l][k] = b1 * mb[l][k] + (1 - b1) * g;
        vb[l][k] = b2 * vb[l][k] + (1 - b2) * g * g;
        B[k] -= (lr * (mb[l][k] / c1)) / (Math.sqrt(vb[l][k] / c2) + 1e-8);
      }
    }
  }
  return net;
}

export interface PruningTask {
  train: Labeled[];
  test: Labeled[];
  dense: MLP;
  denseAccuracy: number;
}

/** Data and a trained dense ReLU network for one task and seed. */
export function pruningTask(kind: Dataset2D, seed: number): PruningTask {
  const rng = new Random(seed);
  const data = makeDataset(kind, 320, kind === 'spiral' ? 0.08 : 0.12, rng);
  const { train, test } = trainTestSplit(data, 0.35, rng);
  const init = createMLP(PRUNE_SIZES, 'relu', rng);
  const dense = trainAdam(init, train, kind === 'spiral' ? 600 : 300, 0.02);
  return { train, test, dense, denseAccuracy: accuracy(dense, test) };
}

export const FINE_TUNE_STEPS = 100;
export const FINE_TUNE_LR = 0.01;

export function fineTune(pruned: MLP, train: readonly Labeled[], masks: Masks): MLP {
  return trainAdam(pruned, train, FINE_TUNE_STEPS, FINE_TUNE_LR, masks);
}

export interface Pruned {
  masks: Masks;
  /** Per hidden layer, the neurons with no kept inputs or no kept outputs: removed, or cut off by the pruning. */
  dead: boolean[][];
}

/** Apply one pruning method. `amount` is the share of weights (magnitude) or of each hidden layer's neurons. */
export function prune(net: MLP, method: PruneMethod, amount: number): Pruned {
  const masks = method === 'magnitude' ? magnitudeMasks(net, amount) : method === 'two-four' ? twoFourMasks(net) : neuronMasks(net, amount).masks;
  return { masks, dead: deadNeurons(net.sizes, masks) };
}

export function deadNeurons(sizes: readonly number[], masks: Masks): boolean[][] {
  const dead: boolean[][] = [];
  for (let h = 1; h < sizes.length - 1; h++) {
    const nin = sizes[h - 1];
    const size = sizes[h];
    const nout = sizes[h + 1];
    const row: boolean[] = [];
    for (let i = 0; i < size; i++) {
      let inputs = 0;
      for (let j = 0; j < nin; j++) inputs += masks[h - 1][i * nin + j];
      let outputs = 0;
      for (let o = 0; o < nout; o++) outputs += masks[h][o * size + i];
      row.push(inputs === 0 || outputs === 0);
    }
    dead.push(row);
  }
  return dead;
}

/** Multiply-adds per prediction once dead neurons are dropped and the remaining layers are packed densely. */
export function packedMacs(sizes: readonly number[], dead: readonly boolean[][]): number {
  const alive = sizes.map((n, l) => (l === 0 || l === sizes.length - 1 ? n : dead[l - 1].filter((d) => !d).length));
  let macs = 0;
  for (let l = 0; l < alive.length - 1; l++) macs += alive[l] * alive[l + 1];
  return macs;
}

export function denseMacs(sizes: readonly number[]): number {
  let macs = 0;
  for (let l = 0; l < sizes.length - 1; l++) macs += sizes[l] * sizes[l + 1];
  return macs;
}

/** The settings each accuracy curve is measured at. */
export const CURVE_LEVELS: Record<'magnitude' | 'neurons', number[]> = {
  magnitude: [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98],
  neurons: [0, 2, 4, 6, 8, 10, 12, 14].map((k) => k / 16),
};
