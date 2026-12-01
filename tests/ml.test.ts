import { describe, expect, it } from 'vitest';
import { Random } from '../src/lib/random';
import { confusionAt, ksStatistic, makeDataset, metricsFrom, prCurve, psi, reliability, rocCurve } from '../src/lib/ml/data';
import { boost, boostPredict, buildTree, eig2, kmeansInit, kmeansStep, knnProb, lasso, logisticProb, olsLine, pca2, ridge, solve, trainLogistic, trainSVM, treeProb, treeStats, type Vec2 } from '../src/lib/ml/models';
import { conv2d, createMLP, deepStats, forward, neuronTrace, optimize, predictProb, SURFACES, trainStep } from '../src/lib/ml/neural';
import { attention, bm25, bpeEncode, bpeTrain, chunkWords, cooccurrence, cosine, nextDist, ppmi, shapeDist, terms, topEigen, trainNgram } from '../src/lib/ml/language';
import { CHINCHILLA, chinchillaLoss, computeOptimal, inferenceMemory, MODEL_PRESETS, paramCount, planParallel, quantize, ridgePoint, roofline, GPUS, simulateBatching, trainingMemory } from '../src/lib/ml/systems';
import { alphaBar, ddimSample, idealDenoise, makeShape } from '../src/lib/ml/generative';
import { GRIDS, greedyPath, qLearning, runBandit } from '../src/lib/ml/rl';

describe('metrics', () => {
  it('ROC AUC is 1 for perfect ranking, 0 for reversed and 0.5 for ties', () => {
    expect(rocCurve([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]).auc).toBeCloseTo(1);
    expect(rocCurve([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]).auc).toBeCloseTo(0);
    expect(rocCurve([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]).auc).toBeCloseTo(0.5);
  });

  it('AUC equals the probability that a positive outranks a negative', () => {
    const scores = [0.9, 0.3, 0.6, 0.4, 0.8, 0.1];
    const labels = [1, 1, 0, 0, 1, 0];
    let wins = 0;
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) if (labels[i] === 1 && labels[j] === 0) wins += scores[i] > scores[j] ? 1 : 0;
    expect(rocCurve(scores, labels).auc).toBeCloseTo(wins / 9);
  });

  it('computes confusion-matrix metrics', () => {
    const c = confusionAt([0.9, 0.7, 0.4, 0.2], [1, 0, 1, 0], 0.5);
    expect(c).toEqual({ tp: 1, fp: 1, fn: 1, tn: 1 });
    const m = metricsFrom(c);
    expect(m.precision).toBeCloseTo(0.5);
    expect(m.recall).toBeCloseTo(0.5);
    expect(m.f1).toBeCloseTo(0.5);
  });

  it('average precision is 1 for a perfect ranking', () => {
    expect(prCurve([0.9, 0.8, 0.3], [1, 1, 0]).ap).toBeCloseTo(1);
  });

  it('a calibrated model has small ECE and an overconfident one a large ECE', () => {
    const rng = new Random(3);
    const probs: number[] = [];
    const calibrated: number[] = [];
    const overconfident: number[] = [];
    for (let i = 0; i < 20000; i++) {
      const p = rng.next();
      probs.push(p);
      calibrated.push(rng.next() < p ? 1 : 0);
      overconfident.push(rng.next() < 0.5 + (p - 0.5) * 0.4 ? 1 : 0);
    }
    expect(reliability(probs, calibrated).ece).toBeLessThan(0.02);
    expect(reliability(probs, overconfident).ece).toBeGreaterThan(0.1);
  });

  it('drift statistics are ~0 for the same distribution and grow with a shift', () => {
    const rng = new Random(5);
    const a = Array.from({ length: 4000 }, () => rng.normal(0, 1));
    const b = Array.from({ length: 4000 }, () => rng.normal(0, 1));
    const c = Array.from({ length: 4000 }, () => rng.normal(0.5, 1));
    expect(psi(a, b)).toBeLessThan(0.02);
    expect(psi(a, c)).toBeGreaterThan(0.15);
    expect(ksStatistic(a, b)).toBeLessThan(0.05);
    expect(ksStatistic(a, c)).toBeGreaterThan(0.15);
  });
});

describe('classic models', () => {
  it('solves linear systems and fits lines exactly', () => {
    expect(solve([[2, 1], [1, 3]], [3, 5]).map((v) => +v.toFixed(9))).toEqual([0.8, 1.4]);
    const fit = olsLine([0, 1, 2, 3], [1, 3, 5, 7]);
    expect(fit.slope).toBeCloseTo(2);
    expect(fit.intercept).toBeCloseTo(1);
  });

  it('ridge shrinks coefficients but not the intercept', () => {
    const X = [[1, -1], [1, 0], [1, 1]];
    const y = [0, 1, 2];
    expect(ridge(X, y, 0)[1]).toBeCloseTo(1);
    const shrunk = ridge(X, y, 2);
    expect(shrunk[1]).toBeCloseTo(0.5);
    expect(shrunk[0]).toBeCloseTo(1);
  });

  it('lasso zeroes out weak features and keeps strong ones', () => {
    const rng = new Random(11);
    const X = Array.from({ length: 200 }, () => [rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1)]);
    const y = X.map((r) => 2 * r[0] + 0.05 * r[1] + rng.normal(0, 0.1));
    const w = lasso(X, y, 0.2);
    expect(w[0]).toBeGreaterThan(1.5);
    expect(w[1]).toBe(0);
    expect(w[2]).toBe(0);
    expect(lasso(X, y, 10).every((v) => v === 0)).toBe(true);
  });

  it('logistic regression separates blobs; quadratic features crack circles', () => {
    const rng = new Random(2);
    const blobs = makeDataset('blobs', 200, 0, rng);
    const lin = trainLogistic(blobs, { map: 'linear', lr: 1, epochs: 300 });
    const acc = blobs.filter((d) => (logisticProb(lin, d.x, d.y) > 0.5 ? 1 : 0) === d.label).length / blobs.length;
    expect(acc).toBeGreaterThan(0.9);
    expect(lin.losses[lin.losses.length - 1]).toBeLessThan(lin.losses[0]);
    const circles = makeDataset('circles', 200, 0.02, rng);
    const quad = trainLogistic(circles, { map: 'quadratic', lr: 2, epochs: 600 });
    const accQ = circles.filter((d) => (logisticProb(quad, d.x, d.y) > 0.5 ? 1 : 0) === d.label).length / circles.length;
    expect(accQ).toBeGreaterThan(0.95);
  });

  it('k-NN with k = 1 reproduces training labels', () => {
    const data = makeDataset('moons', 60, 0.05, new Random(4));
    for (const d of data.slice(0, 10)) expect(knnProb(data, 1, d.x, d.y)).toBe(d.label);
  });

  it('a deep enough tree solves XOR and a depth-0 tree predicts the base rate', () => {
    // Greedy splitting struggles on XOR: the first split has almost no gain, so it needs extra depth.
    const data = makeDataset('xor', 200, 0, new Random(8));
    const acc = (depth: number) => {
      const tree = buildTree(data, depth);
      return data.filter((d) => (treeProb(tree, d.x, d.y) > 0.5 ? 1 : 0) === d.label).length / data.length;
    };
    expect(acc(2)).toBeLessThan(0.8);
    expect(acc(10)).toBe(1);
    expect(treeStats(buildTree(data, 10)).depth).toBeLessThan(10);
    const stump = buildTree(data, 0);
    expect(stump.value).toBeCloseTo(data.filter((d) => d.label).length / data.length);
  });

  it('gradient boosting drives training error down tree by tree', () => {
    const rng = new Random(6);
    const xs = Array.from({ length: 80 }, () => rng.next());
    const ys = xs.map((x) => Math.sin(6 * x) + rng.normal(0, 0.1));
    const m = boost(xs, ys, 60, 0.3);
    const mse = (k: number) => xs.reduce((s, x, i) => s + (boostPredict(m, x, k) - ys[i]) ** 2, 0) / xs.length;
    expect(mse(60)).toBeLessThan(mse(10));
    expect(mse(10)).toBeLessThan(mse(0));
  });

  it('an RBF-kernel SVM separates circles', () => {
    const rng = new Random(9);
    const data = makeDataset('circles', 120, 0.03, rng);
    const svm = trainSVM(data, { kernel: 'rbf', C: 10, gamma: 4, iters: 4000, rng });
    const acc = data.filter((d) => (svm.decision(d.x, d.y) > 0 ? 1 : 0) === d.label).length / data.length;
    expect(acc).toBeGreaterThan(0.9);
  });

  it('k-means never increases inertia', () => {
    const rng = new Random(12);
    const pts: Vec2[] = Array.from({ length: 150 }, (_, i) => [rng.normal(i % 3, 0.2), rng.normal((i % 3) * 0.5, 0.2)]);
    let cs = kmeansInit(pts, 3, 'plusplus', rng);
    let last = Infinity;
    for (let i = 0; i < 10; i++) {
      const r = kmeansStep(pts, cs);
      expect(r.inertia).toBeLessThanOrEqual(last + 1e-9);
      last = r.inertia;
      cs = r.centroids;
    }
  });

  it('PCA finds the direction of a stretched cloud', () => {
    const rng = new Random(1);
    const pts: Vec2[] = Array.from({ length: 2000 }, () => {
      const t = rng.normal(0, 2);
      const e = rng.normal(0, 0.2);
      return [t / Math.SQRT2 - e / Math.SQRT2, t / Math.SQRT2 + e / Math.SQRT2];
    });
    const p = pca2(pts);
    expect(p.values[0] / (p.values[0] + p.values[1])).toBeGreaterThan(0.98);
    expect(Math.abs(Math.abs(p.vectors[0][0]) - Math.SQRT1_2)).toBeLessThan(0.02);
  });

  it('eigen-decomposes 2 × 2 matrices, flagging rotations as complex', () => {
    const e = eig2(3, 1, 0, 2);
    expect(e.real).toBe(true);
    expect(e.values[0]).toBeCloseTo(3);
    expect(e.values[1]).toBeCloseTo(2);
    expect(eig2(0, -1, 1, 0).real).toBe(false);
  });
});

describe('neural networks', () => {
  it('backprop gradients match finite differences', () => {
    const rng = new Random(21);
    const net = createMLP([2, 3, 2, 1], 'tanh', rng);
    const xs = [[0.3, -0.7], [-0.5, 0.2], [0.9, 0.4]];
    const ys = [1, 0, 1];
    const loss = () =>
      xs.reduce((s, x, i) => {
        const p = predictProb(net, x);
        return s - (ys[i] ? Math.log(p) : Math.log(1 - p));
      }, 0) / xs.length;
    // Read the analytic gradient as the change trainStep makes with a tiny learning rate.
    const lr = 1e-6;
    const before = net.W[0][1];
    const copy = { ...net, W: net.W.map((w) => w.slice()), b: net.b.map((b) => b.slice()) };
    trainStep(copy, xs, ys, lr);
    const analytic = (before - copy.W[0][1]) / lr;
    const h = 1e-5;
    net.W[0][1] = before + h;
    const up = loss();
    net.W[0][1] = before - h;
    const down = loss();
    net.W[0][1] = before;
    expect(analytic).toBeCloseTo((up - down) / (2 * h), 4);
  });

  it('a small MLP learns XOR', () => {
    const rng = new Random(5);
    const data = makeDataset('xor', 200, 0.02, rng);
    const net = createMLP([2, 8, 8, 1], 'tanh', rng);
    for (let e = 0; e < 300; e++) trainStep(net, data.map((d) => [d.x, d.y]), data.map((d) => d.label), 0.5);
    const acc = data.filter((d) => (predictProb(net, [d.x, d.y]) > 0.5 ? 1 : 0) === d.label).length / data.length;
    expect(acc).toBeGreaterThan(0.9);
  });

  it('forward returns one activation vector per layer', () => {
    const net = createMLP([2, 5, 3, 1], 'relu', new Random(1));
    const { a, z } = forward(net, [0.1, 0.2]);
    expect(a.map((v) => v.length)).toEqual([2, 5, 3, 1]);
    expect(z.length).toBe(3);
  });

  it('sigmoid nets with small weights lose gradient with depth; He-initialised ReLU nets keep it', () => {
    const small = deepStats(12, 32, 'sigmoid', 'small', new Random(3));
    expect(small.gradNorm[0]).toBeLessThan(small.gradNorm[11] * 1e-6);
    const he = deepStats(12, 64, 'relu', 'he', new Random(3), 16);
    const ratio = he.gradNorm[0] / he.gradNorm[11];
    expect(ratio).toBeGreaterThan(0.1);
    expect(ratio).toBeLessThan(10);
  });

  it('gradient descent converges on a bowl and diverges with too large a step', () => {
    const path = optimize(SURFACES.bowl, [1.5, -1], 'sgd', 0.1, 200);
    const [x, y] = path[path.length - 1];
    expect(Math.hypot(x, y)).toBeLessThan(1e-3);
    const blown = optimize(SURFACES.bowl, [1.5, -1], 'sgd', 1.2, 200);
    expect(blown.length).toBeLessThan(200);
  });

  it('Adam reaches the Rosenbrock minimum region', () => {
    const path = optimize(SURFACES.rosenbrock, SURFACES.rosenbrock.start, 'adam', 0.05, 3000);
    const [x, y] = path[path.length - 1];
    expect(Math.hypot(x - 1, y - 1)).toBeLessThan(0.1);
  });

  it('convolution with an identity kernel returns the image, and padding preserves size', () => {
    const img = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
    const id = [[0, 0, 0], [0, 1, 0], [0, 0, 0]];
    expect(conv2d(img, id, 1, 1)).toEqual(img);
    expect(conv2d(img, id, 1, 0)).toEqual([[5]]);
    expect(conv2d([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], [[1, 1], [1, 1]], 2, 0)).toEqual([[14, 22], [46, 54]]);
  });

  it('the single-neuron trace matches finite differences', () => {
    const t = neuronTrace(0.5, -1, 0.8, 0.3, 0.1, 1);
    const h = 1e-6;
    const L = (w1: number) => neuronTrace(0.5, -1, w1, 0.3, 0.1, 1).loss;
    expect(t.dLdw1).toBeCloseTo((L(0.8 + h) - L(0.8 - h)) / (2 * h), 6);
  });
});

describe('language models', () => {
  it('BPE merges the most frequent pair first and round-trips text', () => {
    const merges = bpeTrain('low low low lower lowest', 3);
    // (l,o) and (o,w) both appear 5 times; ties go to the alphabetically first pair.
    expect(merges[0]).toEqual(['l', 'o']);
    expect(merges[1]).toEqual(['lo', 'w']);
    const text = 'lower lowest low';
    expect(bpeEncode(text, merges).join('')).toBe(text);
    expect(bpeEncode(text, bpeTrain('low low low lower lowest', 20)).length).toBeLessThan(text.length);
  });

  it('n-gram distributions sum to one and decoding knobs reshape them', () => {
    const m = trainNgram('the cat sat on the mat. the cat ate.', 2);
    const d = nextDist(m, 'th');
    expect(d.reduce((s, x) => s + x.p, 0)).toBeCloseTo(1);
    expect(d[0].token).toBe('e');
    const greedy = shapeDist(nextDist(m, 'a'), { temperature: 0.01 });
    expect(greedy[0].p).toBeGreaterThan(0.99);
    const nucleus = shapeDist([{ token: 'a', p: 0.6 }, { token: 'b', p: 0.3 }, { token: 'c', p: 0.1 }], { temperature: 1, topP: 0.8 });
    expect(nucleus.map((x) => x.token)).toEqual(['a', 'b']);
    expect(shapeDist([{ token: 'a', p: 0.6 }, { token: 'b', p: 0.3 }, { token: 'c', p: 0.1 }], { temperature: 1, topK: 1 })).toEqual([{ token: 'a', p: 1 }]);
  });

  it('attention rows are probability distributions and the causal mask hides the future', () => {
    const rng = new Random(2);
    const X = Array.from({ length: 5 }, () => Array.from({ length: 4 }, () => rng.normal(0, 1)));
    const { weights, out } = attention(X, X, X, { causal: true, scale: true });
    for (const row of weights) expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1);
    expect(weights[0].slice(1).every((v) => v === 0)).toBe(true);
    expect(out[0]).toEqual(X[0]);
  });

  it('co-occurrence embeddings put words that share contexts together', () => {
    const sents = ['the cat drinks milk', 'the dog drinks water', 'the cat chases the dog', 'a dog drinks milk', 'a cat drinks water', 'stocks fell sharply today', 'bonds fell today', 'stocks rose today'].map((s) => s.split(' '));
    const { vocab, M } = cooccurrence(sents, 2);
    expect(M[vocab.indexOf('cat')][vocab.indexOf('drinks')]).toBe(M[vocab.indexOf('drinks')][vocab.indexOf('cat')]);
    const P = ppmi(M);
    expect(P.flat().every((v) => v >= 0)).toBe(true);
    const { vectors, values } = topEigen(P, 4, new Random(1));
    const emb = (w: string) => vectors.map((v, k) => v[vocab.indexOf(w)] * Math.sqrt(Math.abs(values[k])));
    expect(cosine(emb('cat'), emb('dog'))).toBeGreaterThan(cosine(emb('cat'), emb('stocks')));
  });

  it('BM25 ranks the document containing the query terms first', () => {
    const docs = ['the gpu has high memory bandwidth', 'cats sleep all day', 'memory bandwidth limits decoding speed'].map(terms);
    const s = bm25(docs, terms('memory bandwidth decoding'));
    expect(s.indexOf(Math.max(...s))).toBe(2);
    expect(s[1]).toBe(0);
  });

  it('chunks text with overlap', () => {
    const chunks = chunkWords('a b c d e f g h', 4, 2);
    expect(chunks).toEqual(['a b c d', 'c d e f', 'e f g h']);
  });
});

describe('systems', () => {
  const m7 = MODEL_PRESETS[1];

  it('counts transformer parameters', () => {
    expect(paramCount(m7) / 1e9).toBeCloseTo(6.57, 1);
  });

  it('mixed-precision Adam costs 16 bytes per parameter before activations', () => {
    const mem = trainingMemory(m7, { batch: 1, seq: 2048, optimizer: 'adam', recompute: false, flash: true });
    expect((mem.weights + mem.grads + mem.optimizer) / paramCount(m7)).toBe(16);
    expect(mem.activations).toBe(2048 * 4096 * 34 * 32);
    const recompute = trainingMemory(m7, { batch: 1, seq: 2048, optimizer: 'adam', recompute: true, flash: true });
    expect(recompute.activations).toBe(2 * 2048 * 4096 * 32);
  });

  it('sizes the KV cache: 2 × layers × KV heads × head dim × bytes × tokens', () => {
    const mem = inferenceMemory(m7, { precision: 'bf16', kvPrecision: 'bf16', batch: 1, tokens: 8192 });
    expect(mem.kv).toBe(2 * 32 * 8 * 128 * 2 * 8192);
    expect(mem.weights).toBe(paramCount(m7) * 2);
  });

  it('roofline: memory-bound below the ridge point, compute-bound above', () => {
    const h100 = GPUS[2];
    const ridge = ridgePoint(h100);
    expect(ridge).toBeCloseTo(989 / 3.35, 5);
    expect(roofline(h100, ridge / 10) / (h100.tflops * 1e11)).toBeCloseTo(1, 9);
    expect(roofline(h100, ridge * 10)).toBe(h100.tflops * 1e12);
  });

  it('ZeRO-3 shards all model states across data-parallel ranks; the bubble follows (p − 1)/(m + p − 1)', () => {
    const base = planParallel({ params: 7e9, gpus: 8, tp: 1, pp: 1, zero: 0, microbatches: 1 });
    expect(base.total).toBe(16 * 7e9);
    const z3 = planParallel({ params: 7e9, gpus: 8, tp: 1, pp: 1, zero: 3, microbatches: 1 });
    expect(z3.total).toBeCloseTo((16 * 7e9) / 8);
    const pp = planParallel({ params: 7e9, gpus: 8, tp: 2, pp: 4, zero: 0, microbatches: 12 });
    expect(pp.bubble).toBeCloseTo(3 / 15);
    expect(pp.dp).toBe(1);
  });

  it('quantisation error falls with more bits and with smaller groups when there are outliers', () => {
    const rng = new Random(4);
    const w = Array.from({ length: 1024 }, (_, i) => (i % 97 === 0 ? 8 : rng.normal(0, 1)));
    expect(quantize(w, 8, null).mse).toBeLessThan(quantize(w, 4, null).mse);
    expect(quantize(w, 4, 32).mse).toBeLessThan(quantize(w, 4, null).mse);
    expect(quantize([0.5, -1, 1], 8, null).levels).toBe(255);
  });

  it('Chinchilla: loss falls with compute and the optimal model grows', () => {
    const a = computeOptimal(1e21);
    const b = computeOptimal(1e23);
    expect(b.N).toBeGreaterThan(a.N);
    expect(b.loss).toBeLessThan(a.loss);
    expect(chinchillaLoss(1e30, 1e30)).toBeCloseTo(CHINCHILLA.E, 2);
    expect(b.D / b.N).toBeGreaterThan(5);
    expect(b.D / b.N).toBeLessThan(200);
  });

  it('continuous batching beats static batching under load', () => {
    const run = (mode: 'static' | 'continuous') => simulateBatching({ mode, maxBatch: 16, ratePerSec: 20, meanTokens: 100, requests: 600, baseMs: 20, perSeqMs: 0.5, rng: new Random(7) });
    const s = run('static');
    const c = run('continuous');
    expect(c.meanLatency).toBeLessThan(s.meanLatency);
    expect(c.utilisation).toBeGreaterThan(s.utilisation);
  });
});

describe('diffusion', () => {
  it('the noise schedule decreases from 1 to ~0', () => {
    expect(alphaBar(0)).toBeGreaterThan(0.999);
    expect(alphaBar(1)).toBeLessThan(0.001);
    expect(alphaBar(0.3)).toBeGreaterThan(alphaBar(0.6));
  });

  it('near t = 0 the ideal denoiser returns the nearest data point; sampling lands on the data', () => {
    const rng = new Random(3);
    const data = makeShape('ring', 120, rng);
    const near = idealDenoise([data[5][0] + 0.001, data[5][1]], 0.001, data);
    expect(Math.hypot(near[0] - data[5][0], near[1] - data[5][1])).toBeLessThan(1e-3);
    const hist = ddimSample(data, 40, 60, rng);
    const final = hist[hist.length - 1];
    const dist = (p: Vec2) => Math.min(...data.map((d) => Math.hypot(d[0] - p[0], d[1] - p[1])));
    const ds = final.map(dist);
    expect(ds.reduce((s, v) => s + v, 0) / ds.length).toBeLessThan(0.04);
    expect(Math.max(...ds)).toBeLessThan(0.15);
  });
});

describe('reinforcement learning', () => {
  it('Q-learning finds a path to the goal', () => {
    const g = GRIDS['open field'];
    const { Q } = qLearning(g, 400, { alpha: 0.5, gamma: 0.95, epsilon: 0.1, rng: new Random(1) });
    const path = greedyPath(g, Q);
    expect(path[path.length - 1]).toBe(g.goal);
  });

  it('Thompson sampling concentrates on the best arm', () => {
    const r = runBandit([0.2, 0.5, 0.6], 3000, 'thompson', new Random(4));
    expect(r.pulls[2] / 3000).toBeGreaterThan(0.6);
    expect(r.regret.every((v, i) => i === 0 || v >= r.regret[i - 1])).toBe(true);
  });
});
