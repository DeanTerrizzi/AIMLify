/**
 * Causal inference helpers for the causal-DAG lab: a linear structural causal model with a confounder,
 * a mediator, a collider, a cause of the treatment, a cause of the outcome and an optional hidden
 * confounder; regression estimates of the treatment effect under any adjustment set; and the path
 * analysis that says whether an adjustment set is valid.
 */
import { solveSPD } from '../mathx';
import { Random } from '../random';

/** Variables you can adjust for. U, the hidden confounder, is unobserved, so it can't be adjusted for. */
export type DagVar = 'C' | 'M' | 'K' | 'P' | 'Z';
export const ADJUSTABLE: readonly DagVar[] = ['C', 'M', 'K', 'P', 'Z'];

/** Edges of the lab's causal graph (U → T and U → Y exist only when the hidden confounder is on). */
export const DAG_EDGES: readonly (readonly [string, string])[] = [
  ['Z', 'T'],
  ['C', 'T'],
  ['C', 'Y'],
  ['P', 'Y'],
  ['T', 'Y'],
  ['T', 'M'],
  ['M', 'Y'],
  ['T', 'K'],
  ['Y', 'K'],
];

const A_Z = 0.8; // Z → T
const A_C = 0.8; // C → T
const A_U = 0.8; // U → T
const B_TM = 0.8; // T → M
const B_MY = 0.5; // M → Y
const C_C = 1.0; // C → Y
const C_P = 1.5; // P → Y
const C_U = 1.0; // U → Y
const K_T = 0.7; // T → K
const K_Y = 0.7; // Y → K

/** The direct effect of T on Y, not passing through M. */
export const TRUE_DIRECT = 0.6;
/** The total effect of T on Y: the direct effect plus the effect through M. */
export const TRUE_TOTAL = TRUE_DIRECT + B_TM * B_MY;

export interface ScmSample {
  n: number;
  Z: Float64Array;
  C: Float64Array;
  P: Float64Array;
  T: Float64Array;
  M: Float64Array;
  Y: Float64Array;
  K: Float64Array;
}

/**
 * Draws n rows from the model. Every noise term is standard normal. U is drawn even when the hidden
 * confounder is off, so switching it on changes nothing else about the sample.
 */
export function simulateScm(n: number, hidden: boolean, rng: Random): ScmSample {
  const s: ScmSample = {
    n,
    Z: new Float64Array(n),
    C: new Float64Array(n),
    P: new Float64Array(n),
    T: new Float64Array(n),
    M: new Float64Array(n),
    Y: new Float64Array(n),
    K: new Float64Array(n),
  };
  for (let i = 0; i < n; i++) {
    const z = rng.normal();
    const c = rng.normal();
    const p = rng.normal();
    const uDraw = rng.normal();
    const u = hidden ? uDraw : 0;
    const t = A_Z * z + A_C * c + A_U * u + rng.normal();
    const m = B_TM * t + rng.normal();
    const y = TRUE_DIRECT * t + B_MY * m + C_C * c + C_P * p + C_U * u + rng.normal();
    const k = K_T * t + K_Y * y + rng.normal();
    s.Z[i] = z;
    s.C[i] = c;
    s.P[i] = p;
    s.T[i] = t;
    s.M[i] = m;
    s.Y[i] = y;
    s.K[i] = k;
  }
  return s;
}

/** Ordinary least squares of Y on an intercept, T and the controls: T's coefficient and its standard error. */
export function olsEffect(s: ScmSample, controls: readonly DagVar[]): { coef: number; se: number } {
  const cols = [s.T, ...controls.map((v) => s[v])];
  const p = cols.length + 1;
  const XtX = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const Xty = new Array<number>(p).fill(0);
  const row = new Array<number>(p).fill(1);
  for (let i = 0; i < s.n; i++) {
    for (let j = 1; j < p; j++) row[j] = cols[j - 1][i];
    for (let a = 0; a < p; a++) {
      Xty[a] += row[a] * s.Y[i];
      for (let b = 0; b <= a; b++) XtX[a][b] += row[a] * row[b];
    }
  }
  for (let a = 0; a < p; a++) for (let b = a + 1; b < p; b++) XtX[a][b] = XtX[b][a];
  const beta = solveSPD(XtX, Xty);
  let rss = 0;
  for (let i = 0; i < s.n; i++) {
    let pred = beta[0];
    for (let j = 1; j < p; j++) pred += beta[j] * cols[j - 1][i];
    rss += (s.Y[i] - pred) ** 2;
  }
  const unit = new Array<number>(p).fill(0);
  unit[1] = 1;
  const inv = solveSPD(XtX, unit);
  return { coef: beta[1], se: Math.sqrt((rss / Math.max(1, s.n - p)) * inv[1]) };
}

/** T's estimated coefficient in each of `reps` independent samples (sample r uses seed + r). */
export function replicateEstimates(n: number, hidden: boolean, controls: readonly DagVar[], seed: number, reps: number): number[] {
  return Array.from({ length: reps }, (_, r) => olsEffect(simulateScm(n, hidden, new Random(seed + r * 7919)), controls).coef);
}

export interface PathReport {
  /** Non-causal paths from T to Y that the adjustment set leaves open. */
  open: string[];
  /** True when adjusting for the mediator blocks part of the causal effect. */
  blocksMediator: boolean;
  /** True when the regression estimates the total effect without bias. */
  valid: boolean;
  /** A short reason, for the lab's verdict. */
  reason: string;
}

/** Which paths between T and Y an adjustment set leaves open, in the lab's graph. */
export function analysePaths(controls: readonly DagVar[], hidden: boolean): PathReport {
  const has = (v: DagVar) => controls.includes(v);
  const open: string[] = [];
  if (!has('C')) open.push('T ← C → Y');
  if (hidden) open.push('T ← U → Y');
  if (has('K')) open.push('T → K ← Y');
  const blocksMediator = has('M');
  const valid = open.length === 0 && !blocksMediator;
  const reason = hidden
    ? "U can't be adjusted"
    : !has('C')
      ? 'path via C is open'
      : has('K')
        ? 'collider K adjusted'
        : blocksMediator
          ? 'M blocks the effect'
          : 'backdoors all shut';
  return { open, blocksMediator, valid, reason };
}
