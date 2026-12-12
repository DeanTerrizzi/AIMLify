/**
 * Graph machine learning helpers for the message-passing lab: a community graph with node classes,
 * noisy node features, GCN-style propagation (with an optional APPNP-style teleport back to the
 * starting features), a nearest-centroid classifier and a force-directed layout for drawing.
 */
import type { Random } from '../random';

export interface CommunityGraph {
  n: number;
  classes: number;
  /** Class of each node; classes are equal-sized blocks of consecutive node ids. */
  labels: number[];
  /** Undirected edges, each listed once with i < j. */
  edges: [number, number][];
  neighbours: number[][];
}

/**
 * A stochastic block model with an expected average degree and edge homophily: the expected share of
 * edges that join two nodes of the same class. Nodes left without edges get one, so none is isolated.
 */
export function makeCommunityGraph(n: number, classes: number, degree: number, homophily: number, rng: Random): CommunityGraph {
  const size = Math.floor(n / classes);
  const labels = Array.from({ length: n }, (_, i) => Math.min(classes - 1, Math.floor(i / size)));
  const pIn = Math.min(1, (homophily * degree) / (size - 1));
  const pOut = Math.min(1, ((1 - homophily) * degree) / (n - size));
  const adj = Array.from({ length: n }, () => new Set<number>());
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (rng.next() < (labels[i] === labels[j] ? pIn : pOut)) {
        adj[i].add(j);
        adj[j].add(i);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (adj[i].size > 0) continue;
    const same = rng.next() < homophily;
    const candidates = labels.map((_, j) => j).filter((j) => j !== i && (labels[j] === labels[i]) === same);
    const j = candidates[rng.int(0, candidates.length - 1)];
    adj[i].add(j);
    adj[j].add(i);
  }
  const edges: [number, number][] = [];
  adj.forEach((set, i) => set.forEach((j) => i < j && edges.push([i, j])));
  return { n, classes, labels, edges, neighbours: adj.map((set) => [...set].sort((a, b) => a - b)) };
}

/** Share of edges whose two ends have the same class. */
export function edgeHomophily(g: CommunityGraph): number {
  if (!g.edges.length) return 0;
  return g.edges.filter(([i, j]) => g.labels[i] === g.labels[j]).length / g.edges.length;
}

/**
 * Two-dimensional node features: each class has a mean on a circle (radius 1 around (centre, centre)),
 * and every node adds Gaussian noise. The features are deliberately not centred on zero, like most real
 * features, which is what makes over-smoothing visible.
 */
export function makeNodeFeatures(g: CommunityGraph, noise: number, rng: Random, centre = 1.5): number[][] {
  return g.labels.map((c) => {
    const angle = Math.PI / 2 + (2 * Math.PI * c) / g.classes;
    return [centre + Math.cos(angle) + rng.normal(0, noise), centre + Math.sin(angle) + rng.normal(0, noise)];
  });
}

/** Marks `perClass` random nodes of each class as labelled (training) nodes. */
export function pickLabelled(g: CommunityGraph, perClass: number, rng: Random): boolean[] {
  const labelled = new Array<boolean>(g.n).fill(false);
  for (let c = 0; c < g.classes; c++) {
    const members = g.labels.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0);
    for (let k = members.length - 1; k > 0; k--) {
      const r = rng.int(0, k);
      [members[k], members[r]] = [members[r], members[k]];
    }
    members.slice(0, perClass).forEach((i) => (labelled[i] = true));
  }
  return labelled;
}

/** Degrees after adding a self-loop to every node. */
export function selfLoopDegrees(g: CommunityGraph): number[] {
  return g.neighbours.map((nb) => nb.length + 1);
}

/** One GCN propagation step: H' = D̃^(-1/2) (A + I) D̃^(-1/2) H. */
export function gcnStep(g: CommunityGraph, H: number[][]): number[][] {
  const d = selfLoopDegrees(g);
  return H.map((row, i) => {
    const out = row.map((v) => v / d[i]);
    for (const j of g.neighbours[i]) {
      const w = 1 / Math.sqrt(d[i] * d[j]);
      for (let f = 0; f < out.length; f++) out[f] += w * H[j][f];
    }
    return out;
  });
}

/**
 * Feature matrices after 0, 1, …, `layers` propagation steps. Each step is H ← (1 − α) Â H + α X, so
 * α = 0 is plain GCN-style smoothing (as in SGC) and α > 0 is APPNP's personalised-PageRank propagation.
 */
export function propagate(g: CommunityGraph, X: number[][], layers: number, alpha = 0): number[][][] {
  const out = [X.map((r) => [...r])];
  for (let k = 0; k < layers; k++) {
    const next = gcnStep(g, out[k]);
    out.push(next.map((row, i) => row.map((v, f) => (1 - alpha) * v + alpha * X[i][f])));
  }
  return out;
}

/** Classifies every node by the nearest class mean of the labelled nodes' features. */
export function nearestCentroid(H: number[][], labels: number[], labelled: boolean[], classes: number): { pred: number[]; centroids: number[][] } {
  const dim = H[0]?.length ?? 0;
  const centroids = Array.from({ length: classes }, (_, c) => {
    const rows = H.filter((_, i) => labelled[i] && labels[i] === c);
    return Array.from({ length: dim }, (_, f) => rows.reduce((s, r) => s + r[f], 0) / Math.max(1, rows.length));
  });
  const pred = H.map((row) => {
    let best = 0;
    let bestDist = Infinity;
    centroids.forEach((m, c) => {
      const dist = m.reduce((s, v, f) => s + (row[f] - v) ** 2, 0);
      if (dist < bestDist) {
        bestDist = dist;
        best = c;
      }
    });
    return best;
  });
  return { pred, centroids };
}

/** Accuracy of `pred` on the nodes where `mask` is true. */
export function accuracyOn(pred: number[], labels: number[], mask: boolean[]): number {
  let hit = 0;
  let total = 0;
  pred.forEach((p, i) => {
    if (!mask[i]) return;
    total++;
    if (p === labels[i]) hit++;
  });
  return total ? hit / total : 0;
}

/**
 * Between-class scatter divided by within-class scatter (traces): how far apart the class means are,
 * compared with how spread out each class is. It doesn't depend on the overall scale of the features.
 */
export function classSeparation(H: number[][], labels: number[], classes: number): number {
  const dim = H[0]?.length ?? 0;
  const mean = Array.from({ length: dim }, (_, f) => H.reduce((s, r) => s + r[f], 0) / H.length);
  let between = 0;
  let within = 0;
  for (let c = 0; c < classes; c++) {
    const rows = H.filter((_, i) => labels[i] === c);
    if (!rows.length) continue;
    const m = Array.from({ length: dim }, (_, f) => rows.reduce((s, r) => s + r[f], 0) / rows.length);
    between += rows.length * m.reduce((s, v, f) => s + (v - mean[f]) ** 2, 0);
    within += rows.reduce((s, r) => s + r.reduce((t, v, f) => t + (v - m[f]) ** 2, 0), 0);
  }
  return within > 0 ? between / within : 0;
}

/**
 * Fruchterman–Reingold force-directed layout: edges pull their ends together, every pair of nodes pushes
 * apart, and a cooling step size settles the drawing. Positions are rescaled to fill [0, 1] × [0, 1].
 */
export function layoutGraph(g: CommunityGraph, rng: Random, iterations = 300): [number, number][] {
  const n = g.n;
  const pos: [number, number][] = Array.from({ length: n }, () => [rng.next(), rng.next()]);
  const k = Math.sqrt(1 / n);
  let t = 0.1;
  const cool = t / (iterations + 1);
  for (let it = 0; it < iterations; it++) {
    const disp: [number, number][] = Array.from({ length: n }, () => [0, 0]);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = pos[i][0] - pos[j][0];
        const dy = pos[i][1] - pos[j][1];
        const dist = Math.max(0.01, Math.hypot(dx, dy));
        const f = (k * k) / dist / dist;
        disp[i][0] += dx * f;
        disp[i][1] += dy * f;
        disp[j][0] -= dx * f;
        disp[j][1] -= dy * f;
      }
    }
    for (const [i, j] of g.edges) {
      const dx = pos[i][0] - pos[j][0];
      const dy = pos[i][1] - pos[j][1];
      const dist = Math.max(0.01, Math.hypot(dx, dy));
      const f = dist / k;
      disp[i][0] -= dx * f;
      disp[i][1] -= dy * f;
      disp[j][0] += dx * f;
      disp[j][1] += dy * f;
    }
    for (let i = 0; i < n; i++) {
      // A gentle pull to the centre keeps separate components from drifting to the edges.
      disp[i][0] += (0.5 - pos[i][0]) * 0.3;
      disp[i][1] += (0.5 - pos[i][1]) * 0.3;
      const len = Math.max(1e-9, Math.hypot(disp[i][0], disp[i][1]));
      const step = Math.min(len, t);
      pos[i][0] = Math.min(1, Math.max(0, pos[i][0] + (disp[i][0] / len) * step));
      pos[i][1] = Math.min(1, Math.max(0, pos[i][1] + (disp[i][1] / len) * step));
    }
    t -= cool;
  }
  const xs = pos.map((p) => p[0]);
  const ys = pos.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  return pos.map(([x, y]) => [(x - x0) / (x1 - x0 || 1), (y - y0) / (y1 - y0 || 1)]);
}
