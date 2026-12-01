/** Classic ML models behind the labs, written out plainly so they can be read alongside the lessons. */
import { legendre } from '../mathx';
import { Random } from '../random';
import type { Labeled } from './data';

export type Vec2 = [number, number];

/* ------------------------------ Linear algebra ----------------------------- */

/** Solve A x = b by Gaussian elimination with partial pivoting. A is copied, not modified. */
export function solve(A: readonly number[][], b: readonly number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const piv = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / piv;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / (M[r][r] || 1e-12);
  }
  return x;
}

/** Ridge regression: minimise ‖Xw − y‖² + λ‖w‖², leaving the first column (the intercept) unpenalised. */
export function ridge(X: readonly number[][], y: readonly number[], lambda: number): number[] {
  const p = X[0].length;
  const G = Array.from({ length: p }, () => new Array(p).fill(0));
  const v = new Array(p).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let a = 0; a < p; a++) {
      v[a] += X[i][a] * y[i];
      for (let b = 0; b < p; b++) G[a][b] += X[i][a] * X[i][b];
    }
  }
  for (let a = 1; a < p; a++) G[a][a] += lambda;
  G[0][0] += 1e-10;
  return solve(G, v);
}

/** Ordinary least squares line y = intercept + slope · x. */
export function olsLine(xs: readonly number[], ys: readonly number[]): { slope: number; intercept: number } {
  const [intercept, slope] = ridge(
    xs.map((x) => [1, x]),
    ys,
    0,
  );
  return { slope, intercept };
}

/** Polynomial features on x ∈ [0, 1] using a Legendre basis (numerically stable at high degree). */
export function polyRow(x: number, degree: number): number[] {
  return legendre(2 * x - 1, degree);
}

/** Lasso by coordinate descent on standardised columns of X (no intercept: centre y first). */
export function lasso(X: readonly number[][], y: readonly number[], lambda: number, iters = 300, warm?: number[]): number[] {
  const n = X.length;
  const p = X[0].length;
  const w = warm ? [...warm] : new Array(p).fill(0);
  const colSq = Array.from({ length: p }, (_, j) => X.reduce((s, r) => s + r[j] * r[j], 0) / n);
  const resid = y.map((yi, i) => yi - X[i].reduce((s, xij, j) => s + xij * w[j], 0));
  for (let it = 0; it < iters; it++) {
    let maxChange = 0;
    for (let j = 0; j < p; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) rho += X[i][j] * (resid[i] + X[i][j] * w[j]);
      rho /= n;
      const next = Math.sign(rho) * Math.max(Math.abs(rho) - lambda, 0) / (colSq[j] || 1e-12);
      const d = next - w[j];
      if (d !== 0) {
        for (let i = 0; i < n; i++) resid[i] -= X[i][j] * d;
        w[j] = next;
        maxChange = Math.max(maxChange, Math.abs(d));
      }
    }
    if (maxChange < 1e-9) break;
  }
  return w;
}

/* ---------------------------- Logistic regression --------------------------- */

export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

export type FeatureMap = 'linear' | 'quadratic';

export function features(x: number, y: number, map: FeatureMap): number[] {
  return map === 'linear' ? [1, x, y] : [1, x, y, x * x, y * y, x * y];
}

export interface LogisticModel {
  w: number[];
  map: FeatureMap;
  losses: number[];
}

/** Full-batch gradient descent on the mean log loss (+ optional L2 penalty on non-intercept weights). */
export function trainLogistic(data: readonly Labeled[], opts: { map: FeatureMap; lr: number; epochs: number; l2?: number }): LogisticModel {
  const rows = data.map((d) => features(d.x, d.y, opts.map));
  const w = new Array(rows[0]?.length ?? 3).fill(0);
  const losses: number[] = [];
  const l2 = opts.l2 ?? 0;
  for (let e = 0; e < opts.epochs; e++) {
    const g = new Array(w.length).fill(0);
    let loss = 0;
    for (let i = 0; i < rows.length; i++) {
      const p = sigmoid(rows[i].reduce((s, v, j) => s + v * w[j], 0));
      const t = data[i].label;
      loss -= t ? Math.log(Math.max(p, 1e-12)) : Math.log(Math.max(1 - p, 1e-12));
      for (let j = 0; j < w.length; j++) g[j] += (p - t) * rows[i][j];
    }
    losses.push(loss / rows.length);
    for (let j = 0; j < w.length; j++) w[j] -= opts.lr * (g[j] / rows.length + (j > 0 ? l2 * w[j] : 0));
  }
  return { w, map: opts.map, losses };
}

export function logisticProb(m: LogisticModel, x: number, y: number): number {
  return sigmoid(features(x, y, m.map).reduce((s, v, j) => s + v * m.w[j], 0));
}

/* ----------------------------------- k-NN ----------------------------------- */

/** Fraction of the k nearest training points that belong to class 1. */
export function knnProb(train: readonly Labeled[], k: number, x: number, y: number): number {
  const d = train.map((p) => [(p.x - x) ** 2 + (p.y - y) ** 2, p.label] as const);
  d.sort((a, b) => a[0] - b[0]);
  const kk = Math.min(k, d.length);
  let s = 0;
  for (let i = 0; i < kk; i++) s += d[i][1];
  return kk ? s / kk : 0.5;
}

/* ------------------------------ Decision trees ------------------------------ */

export interface TreeNode {
  /** Fraction of class-1 training points in the node. */
  value: number;
  n: number;
  gini: number;
  feature?: 0 | 1;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export function gini(pos: number, n: number): number {
  if (!n) return 0;
  const p = pos / n;
  return 2 * p * (1 - p);
}

/** Greedy CART: at each node take the axis-aligned split that most reduces weighted Gini impurity. */
export function buildTree(data: readonly Labeled[], maxDepth: number, minLeaf = 1): TreeNode {
  const pos = data.reduce((s, d) => s + d.label, 0);
  const node: TreeNode = { value: data.length ? pos / data.length : 0.5, n: data.length, gini: gini(pos, data.length) };
  if (maxDepth <= 0 || data.length < 2 * minLeaf || node.gini === 0) return node;
  let best = { gain: 1e-12, feature: 0 as 0 | 1, threshold: 0 };
  for (const f of [0, 1] as const) {
    const sorted = [...data].sort((a, b) => (f ? a.y - b.y : a.x - b.x));
    let leftPos = 0;
    for (let i = 0; i < sorted.length - 1; i++) {
      leftPos += sorted[i].label;
      const nl = i + 1;
      const nr = sorted.length - nl;
      const a = f ? sorted[i].y : sorted[i].x;
      const b = f ? sorted[i + 1].y : sorted[i + 1].x;
      if (a === b || nl < minLeaf || nr < minLeaf) continue;
      const imp = (nl * gini(leftPos, nl) + nr * gini(pos - leftPos, nr)) / sorted.length;
      const gain = node.gini - imp;
      if (gain > best.gain) best = { gain, feature: f, threshold: (a + b) / 2 };
    }
  }
  if (best.gain <= 1e-12) return node;
  const key = best.feature ? 'y' : 'x';
  node.feature = best.feature;
  node.threshold = best.threshold;
  node.left = buildTree(
    data.filter((d) => d[key] <= best.threshold),
    maxDepth - 1,
    minLeaf,
  );
  node.right = buildTree(
    data.filter((d) => d[key] > best.threshold),
    maxDepth - 1,
    minLeaf,
  );
  return node;
}

export function treeProb(node: TreeNode, x: number, y: number): number {
  let cur = node;
  while (cur.left && cur.right && cur.feature !== undefined && cur.threshold !== undefined) {
    cur = (cur.feature ? y : x) <= cur.threshold ? cur.left : cur.right;
  }
  return cur.value;
}

export function treeStats(node: TreeNode): { leaves: number; depth: number } {
  if (!node.left || !node.right) return { leaves: 1, depth: 0 };
  const a = treeStats(node.left);
  const b = treeStats(node.right);
  return { leaves: a.leaves + b.leaves, depth: 1 + Math.max(a.depth, b.depth) };
}

/** Rectangular leaf regions inside the given bounding box, for drawing. */
export function treeRegions(node: TreeNode, box: { x0: number; x1: number; y0: number; y1: number }): Array<{ x0: number; x1: number; y0: number; y1: number; value: number }> {
  if (!node.left || !node.right || node.threshold === undefined) return [{ ...box, value: node.value }];
  const t = node.threshold;
  return node.feature
    ? [...treeRegions(node.left, { ...box, y1: Math.min(box.y1, t) }), ...treeRegions(node.right, { ...box, y0: Math.max(box.y0, t) })]
    : [...treeRegions(node.left, { ...box, x1: Math.min(box.x1, t) }), ...treeRegions(node.right, { ...box, x0: Math.max(box.x0, t) })];
}

/* ------------------------- Gradient boosting (1-D) -------------------------- */

export interface Stump {
  threshold: number;
  left: number;
  right: number;
}

/** The single split of x that best fits the residuals r in squared error. */
export function fitStump(xs: readonly number[], rs: readonly number[]): Stump {
  const idx = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const total = rs.reduce((s, r) => s + r, 0);
  let best = { sse: Infinity, threshold: xs[idx[0]], left: 0, right: total / xs.length };
  let leftSum = 0;
  for (let k = 0; k < idx.length - 1; k++) {
    leftSum += rs[idx[k]];
    if (xs[idx[k]] === xs[idx[k + 1]]) continue;
    const nl = k + 1;
    const nr = idx.length - nl;
    const ml = leftSum / nl;
    const mr = (total - leftSum) / nr;
    // SSE up to a constant: −(nl·ml² + nr·mr²).
    const sse = -(nl * ml * ml + nr * mr * mr);
    if (sse < best.sse) best = { sse, threshold: (xs[idx[k]] + xs[idx[k + 1]]) / 2, left: ml, right: mr };
  }
  return { threshold: best.threshold, left: best.left, right: best.right };
}

export interface BoostModel {
  base: number;
  lr: number;
  stumps: Stump[];
}

/** Gradient boosting with squared loss: each stump fits the current residuals, shrunk by the learning rate. */
export function boost(xs: readonly number[], ys: readonly number[], nTrees: number, lr: number): BoostModel {
  const base = ys.reduce((s, y) => s + y, 0) / ys.length;
  const pred = ys.map(() => base);
  const stumps: Stump[] = [];
  for (let t = 0; t < nTrees; t++) {
    const st = fitStump(
      xs,
      ys.map((y, i) => y - pred[i]),
    );
    stumps.push(st);
    for (let i = 0; i < xs.length; i++) pred[i] += lr * (xs[i] <= st.threshold ? st.left : st.right);
  }
  return { base, lr, stumps };
}

export function boostPredict(m: BoostModel, x: number, upTo = m.stumps.length): number {
  let v = m.base;
  for (let t = 0; t < upTo; t++) v += m.lr * (x <= m.stumps[t].threshold ? m.stumps[t].left : m.stumps[t].right);
  return v;
}

/* ------------------------------ Kernel SVM --------------------------------- */

export type Kernel = 'linear' | 'rbf';

export function kernelFn(kind: Kernel, gamma: number): (a: Vec2, b: Vec2) => number {
  // The +1 adds a constant feature, which plays the role of the bias term.
  return kind === 'linear' ? (a, b) => a[0] * b[0] + a[1] * b[1] + 1 : (a, b) => Math.exp(-gamma * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)) + 1;
}

export interface SvmModel {
  decision(x: number, y: number): number;
  /** Indices of training points with non-zero weight. */
  support: number[];
}

/** Kernelised Pegasos: stochastic sub-gradient descent on the hinge loss with regularisation λ = 1/(nC). */
export function trainSVM(data: readonly Labeled[], opts: { kernel: Kernel; C: number; gamma: number; iters: number; rng: Random }): SvmModel {
  const n = data.length;
  const K = kernelFn(opts.kernel, opts.gamma);
  const pts = data.map((d) => [d.x, d.y] as Vec2);
  const ys = data.map((d) => (d.label ? 1 : -1));
  const lambda = 1 / (n * opts.C);
  const alpha = new Array(n).fill(0);
  const gram = pts.map((a) => pts.map((b) => K(a, b)));
  for (let t = 1; t <= opts.iters; t++) {
    const i = opts.rng.int(0, n - 1);
    let s = 0;
    for (let j = 0; j < n; j++) if (alpha[j]) s += alpha[j] * ys[j] * gram[j][i];
    if ((ys[i] * s) / (lambda * t) < 1) alpha[i]++;
  }
  const scale = 1 / (lambda * opts.iters);
  const support = alpha.map((a, i) => (a > 0 ? i : -1)).filter((i) => i >= 0);
  return {
    support,
    decision: (x, y) => {
      let s = 0;
      for (const j of support) s += alpha[j] * ys[j] * K(pts[j], [x, y]);
      return s * scale;
    },
  };
}

/* --------------------------------- k-means --------------------------------- */

export function kmeansInit(points: readonly Vec2[], k: number, method: 'random' | 'plusplus', rng: Random): Vec2[] {
  if (method === 'random') return rng.shuffle(points).slice(0, k).map((p) => [p[0], p[1]] as Vec2);
  const cs: Vec2[] = [[...rng.choice(points)] as Vec2];
  while (cs.length < k) {
    const d2 = points.map((p) => Math.min(...cs.map((c) => (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2)));
    const total = d2.reduce((s, v) => s + v, 0);
    let u = rng.next() * total;
    let i = 0;
    while (i < d2.length - 1 && u > d2[i]) u -= d2[i++];
    cs.push([points[i][0], points[i][1]]);
  }
  return cs;
}

/** One Lloyd iteration: assign every point to its nearest centroid, then move centroids to cluster means. */
export function kmeansStep(points: readonly Vec2[], centroids: readonly Vec2[]): { assign: number[]; centroids: Vec2[]; inertia: number } {
  const assign = points.map((p) => {
    let best = 0;
    let bd = Infinity;
    centroids.forEach((c, j) => {
      const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
      if (d < bd) {
        bd = d;
        best = j;
      }
    });
    return best;
  });
  const next = centroids.map((c, j) => {
    const members = points.filter((_, i) => assign[i] === j);
    if (!members.length) return [c[0], c[1]] as Vec2;
    return [members.reduce((s, p) => s + p[0], 0) / members.length, members.reduce((s, p) => s + p[1], 0) / members.length] as Vec2;
  });
  const inertia = points.reduce((s, p, i) => s + (p[0] - next[assign[i]][0]) ** 2 + (p[1] - next[assign[i]][1]) ** 2, 0);
  return { assign, centroids: next, inertia };
}

/* ---------------------------------- PCA ------------------------------------ */

/** Eigen-decomposition of the symmetric 2 × 2 matrix [[a, b], [b, d]], largest eigenvalue first. */
export function symEig2(a: number, b: number, d: number): { values: [number, number]; vectors: [Vec2, Vec2] } {
  const tr = a + d;
  const disc = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const l1 = tr / 2 + disc;
  const l2 = tr / 2 - disc;
  let v1: Vec2 = Math.abs(b) > 1e-12 ? [l1 - d, b] : a >= d ? [1, 0] : [0, 1];
  const n1 = Math.hypot(v1[0], v1[1]);
  v1 = [v1[0] / n1, v1[1] / n1];
  return { values: [l1, l2], vectors: [v1, [-v1[1], v1[0]]] };
}

export function pca2(points: readonly Vec2[]) {
  const n = points.length;
  const mx = points.reduce((s, p) => s + p[0], 0) / n;
  const my = points.reduce((s, p) => s + p[1], 0) / n;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const [x, y] of points) {
    sxx += (x - mx) ** 2;
    sxy += (x - mx) * (y - my);
    syy += (y - my) ** 2;
  }
  const { values, vectors } = symEig2(sxx / (n - 1), sxy / (n - 1), syy / (n - 1));
  return { mean: [mx, my] as Vec2, values, vectors };
}

/** Eigenvalues (and, when real, unit eigenvectors) of a general 2 × 2 matrix [[a, b], [c, d]]. */
export function eig2(a: number, b: number, c: number, d: number): { real: boolean; values: [number, number]; vectors: Vec2[] } {
  const tr = a + d;
  const det = a * d - b * c;
  const disc = (tr * tr) / 4 - det;
  if (disc < -1e-12) return { real: false, values: [tr / 2, Math.sqrt(-disc)], vectors: [] };
  const s = Math.sqrt(Math.max(0, disc));
  const values: [number, number] = [tr / 2 + s, tr / 2 - s];
  const vectors = values.map((l) => {
    let v: Vec2 = Math.abs(b) > 1e-12 ? [b, l - a] : Math.abs(c) > 1e-12 ? [l - d, c] : Math.abs(l - a) < 1e-12 ? [1, 0] : [0, 1];
    const n = Math.hypot(v[0], v[1]) || 1;
    v = [v[0] / n, v[1] / n];
    return v;
  });
  return { real: true, values, vectors };
}
