/** Recommender-system maths behind the labs: synthetic ratings and matrix factorisation by alternating least squares. */
import { solveSPD } from '../mathx';
import { Random } from '../random';

export const GENRES = ['Action', 'Romance', 'Comedy', 'Drama'] as const;
/** Each genre's direction in a two-dimensional taste space: action vs romance, comedy vs drama. */
const GENRE_DIR: [number, number][] = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

export interface RatingData {
  /** True ratings from 1 to 5 for every user and item. */
  ratings: number[][];
  /** Genre index of each item. */
  genre: number[];
}

/** Ratings driven by two hidden tastes: rating ≈ 3 + 1.3 · (user taste · item direction) + noise, rounded to 1–5. */
export function makeRatings(users: number, items: number, rng: Random, noise = 0.4): RatingData {
  const genre = Array.from({ length: items }, (_, i) => i % GENRES.length);
  const itemVec = genre.map((g) => [GENRE_DIR[g][0] + rng.normal(0, 0.15), GENRE_DIR[g][1] + rng.normal(0, 0.15)]);
  const ratings = Array.from({ length: users }, () => {
    const u = [rng.normal(), rng.normal()];
    return itemVec.map((v) => Math.min(5, Math.max(1, Math.round(3 + 1.3 * (u[0] * v[0] + u[1] * v[1]) + rng.normal(0, noise)))));
  });
  return { ratings, genre };
}

export interface RatingSplit {
  train: boolean[][];
  test: boolean[][];
}

/** Each rating is known with probability `observed`; a fifth of the known ones are held out for testing. */
export function splitRatings(users: number, items: number, observed: number, rng: Random, testShare = 0.2): RatingSplit {
  const train: boolean[][] = [];
  const test: boolean[][] = [];
  for (let u = 0; u < users; u++) {
    train.push([]);
    test.push([]);
    for (let i = 0; i < items; i++) {
      const known = rng.next() < observed;
      const held = known && rng.next() < testShare;
      train[u].push(known && !held);
      test[u].push(held);
    }
  }
  return { train, test };
}

export interface MFResult {
  mean: number;
  P: number[][];
  Q: number[][];
  history: { train: number; test: number }[];
  /** Test RMSE of always predicting the training mean. */
  baseline: number;
}

export function rmseOn(R: readonly number[][], mask: readonly boolean[][], predict: (u: number, i: number) => number): number {
  let s = 0;
  let n = 0;
  R.forEach((row, u) =>
    row.forEach((r, i) => {
      if (!mask[u][i]) return;
      s += (r - predict(u, i)) ** 2;
      n++;
    }),
  );
  return n ? Math.sqrt(s / n) : NaN;
}

/** Solve one side of ALS: each row's factors, with the other side's factors fixed. */
function solveSide(R: readonly number[][], mask: readonly boolean[][], other: readonly number[][], k: number, lambda: number, mean: number, transpose: boolean): number[][] {
  const rows = transpose ? R[0].length : R.length;
  const cols = transpose ? R.length : R[0].length;
  const out: number[][] = [];
  for (let a = 0; a < rows; a++) {
    const A = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? lambda : 0)));
    const b = new Array<number>(k).fill(0);
    for (let c = 0; c < cols; c++) {
      const known = transpose ? mask[c][a] : mask[a][c];
      if (!known) continue;
      const r = (transpose ? R[c][a] : R[a][c]) - mean;
      const v = other[c];
      for (let i = 0; i < k; i++) {
        b[i] += v[i] * r;
        for (let j = 0; j < k; j++) A[i][j] += v[i] * v[j];
      }
    }
    out.push(solveSPD(A, b));
  }
  return out;
}

/** Matrix factorisation of mean-centred ratings by alternating least squares, with L2 penalty `lambda`. */
export function alsFactorise(R: readonly number[][], split: RatingSplit, k: number, lambda: number, iters: number, rng: Random): MFResult {
  let sum = 0;
  let count = 0;
  R.forEach((row, u) =>
    row.forEach((r, i) => {
      if (split.train[u][i]) {
        sum += r;
        count++;
      }
    }),
  );
  const mean = count ? sum / count : 3;
  let P = R.map(() => Array.from({ length: k }, () => rng.normal(0, 0.1)));
  let Q = R[0].map(() => Array.from({ length: k }, () => rng.normal(0, 0.1)));
  const predict = (u: number, i: number) => mean + P[u].reduce((s, x, j) => s + x * Q[i][j], 0);
  const history = [{ train: rmseOn(R, split.train, predict), test: rmseOn(R, split.test, predict) }];
  for (let t = 0; t < iters; t++) {
    P = solveSide(R, split.train, Q, k, lambda, mean, false);
    Q = solveSide(R, split.train, P, k, lambda, mean, true);
    history.push({ train: rmseOn(R, split.train, predict), test: rmseOn(R, split.test, predict) });
  }
  return { mean, P, Q, history, baseline: rmseOn(R, split.test, () => mean) };
}

export function predictRating(m: MFResult, u: number, i: number): number {
  return m.mean + m.P[u].reduce((s, x, j) => s + x * m.Q[i][j], 0);
}
