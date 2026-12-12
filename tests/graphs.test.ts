import { describe, expect, it } from 'vitest';
import {
  accuracyOn,
  classSeparation,
  edgeHomophily,
  gcnStep,
  layoutGraph,
  makeCommunityGraph,
  makeNodeFeatures,
  nearestCentroid,
  pickLabelled,
  propagate,
  selfLoopDegrees,
} from '@/lib/ml/graphs';
import { Random } from '@/lib/random';

describe('graph machine learning helpers', () => {
  it('builds a community graph with the requested homophily and no isolated nodes', () => {
    const g = makeCommunityGraph(300, 3, 6, 0.8, new Random(1));
    expect(g.neighbours.every((nb) => nb.length > 0)).toBe(true);
    expect(g.edges.every(([i, j]) => i < j && g.neighbours[i].includes(j) && g.neighbours[j].includes(i))).toBe(true);
    expect(edgeHomophily(g)).toBeGreaterThan(0.74);
    expect(edgeHomophily(g)).toBeLessThan(0.86);
    const meanDegree = (2 * g.edges.length) / g.n;
    expect(meanDegree).toBeGreaterThan(5);
    expect(meanDegree).toBeLessThan(7);
    expect(g.labels.filter((c) => c === 2)).toHaveLength(100);
  });

  it('keeps the square root of the degrees fixed under GCN propagation', () => {
    const g = makeCommunityGraph(40, 2, 4, 0.7, new Random(2));
    const root = selfLoopDegrees(g).map((d) => [Math.sqrt(d)]);
    gcnStep(g, root).forEach((row, i) => expect(row[0]).toBeCloseTo(root[i][0], 12));
  });

  it('over-smooths: after many layers features collapse onto one shape and accuracy falls', () => {
    const g = makeCommunityGraph(60, 3, 5, 0.85, new Random(5));
    const X = makeNodeFeatures(g, 1.4, new Random(6));
    const labelled = pickLabelled(g, 3, new Random(7));
    expect(labelled.filter(Boolean)).toHaveLength(9);
    const unlabelled = labelled.map((b) => !b);
    const layers = propagate(g, X, 200);
    const acc = layers.map((H) => accuracyOn(nearestCentroid(H, g.labels, labelled, 3).pred, g.labels, unlabelled));
    expect(acc[2] - acc[0]).toBeGreaterThan(0.25);
    expect(Math.max(...acc.slice(0, 21)) - acc[20]).toBeGreaterThan(0.4);
    // Each feature column ends up proportional to the square root of the degree.
    const H = layers[200];
    const d = selfLoopDegrees(g);
    for (const f of [0, 1]) {
      const ratio = H.map((row, i) => row[f] / Math.sqrt(d[i]));
      expect(Math.max(...ratio) - Math.min(...ratio)).toBeLessThan(1e-6);
    }
    expect(classSeparation(layers[2], g.labels, 3)).toBeGreaterThan(5 * classSeparation(X, g.labels, 3));
    expect(classSeparation(H, g.labels, 3)).toBeLessThan(classSeparation(X, g.labels, 3));
  });

  it('teleporting back to the starting features prevents the collapse', () => {
    const g = makeCommunityGraph(60, 3, 5, 0.85, new Random(5));
    const X = makeNodeFeatures(g, 1.4, new Random(6));
    const labelled = pickLabelled(g, 3, new Random(7));
    const unlabelled = labelled.map((b) => !b);
    const alpha = 0.1;
    const layers = propagate(g, X, 200, alpha);
    const H = layers[200];
    // The limit is the APPNP fixed point H = (1 − α) Â H + α X.
    const again = gcnStep(g, H).map((row, i) => row.map((v, f) => (1 - alpha) * v + alpha * X[i][f]));
    again.forEach((row, i) => row.forEach((v, f) => expect(v).toBeCloseTo(H[i][f], 9)));
    expect(accuracyOn(nearestCentroid(H, g.labels, labelled, 3).pred, g.labels, unlabelled)).toBeGreaterThan(0.85);
  });

  it('classifies by the nearest labelled class mean', () => {
    const H = [[0, 0], [10, 0], [1, 0], [9, 0]];
    const { pred, centroids } = nearestCentroid(H, [0, 1, 0, 1], [true, true, false, false], 2);
    expect(centroids).toEqual([[0, 0], [10, 0]]);
    expect(pred).toEqual([0, 1, 0, 1]);
    expect(accuracyOn(pred, [0, 1, 1, 1], [false, false, true, true])).toBe(0.5);
  });

  it('lays a graph out inside the unit square', () => {
    const g = makeCommunityGraph(60, 3, 5, 0.85, new Random(5));
    const pos = layoutGraph(g, new Random(9));
    expect(pos).toHaveLength(60);
    expect(pos.every(([x, y]) => x >= 0 && x <= 1 && y >= 0 && y <= 1)).toBe(true);
    // Linked nodes end up closer together than random pairs.
    const dist = (i: number, j: number) => Math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]);
    const linked = g.edges.reduce((s, [i, j]) => s + dist(i, j), 0) / g.edges.length;
    let all = 0;
    for (let i = 0; i < 60; i++) for (let j = i + 1; j < 60; j++) all += dist(i, j);
    expect(linked).toBeLessThan(0.6 * (all / (60 * 59 / 2)));
  });
});
