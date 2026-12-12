/** Statistical-learning helpers behind the splines and survival labs, written plainly so they can be read alongside the lessons. */
import { normCdf } from '../stats';
import { solve } from './models';

/* ------------------------------ Spline bases ------------------------------ */

/** Cubic truncated-power basis: 1, x, x², x³ and (x − ξ)³₊ for each knot ξ. K knots give K + 4 functions. */
export function truncatedPowerRow(x: number, knots: readonly number[]): number[] {
  return [1, x, x * x, x * x * x, ...knots.map((k) => Math.max(0, x - k) ** 3)];
}

/**
 * Natural cubic spline basis for knots ξ₁ < … < ξ_K, where the first and last are the boundary knots:
 * 1, x, and d_k(x) − d_{K−1}(x) for k = 1 … K − 2, with d_k(x) = ((x − ξ_k)³₊ − (x − ξ_K)³₊) / (ξ_K − ξ_k).
 * Every function is linear beyond the boundary knots. K knots give K functions.
 */
export function naturalSplineRow(x: number, knots: readonly number[]): number[] {
  const K = knots.length;
  const last = knots[K - 1];
  const d = (k: number) => (Math.max(0, x - knots[k]) ** 3 - Math.max(0, x - last) ** 3) / (last - knots[k]);
  const row = [1, x];
  const dLast = d(K - 2);
  for (let k = 0; k < K - 2; k++) row.push(d(k) - dLast);
  return row;
}

/**
 * Penalised least squares: minimise ‖y − Xβ‖² + λ βᵀΩβ. Pass Ω = null for plain least squares.
 * Also returns the effective degrees of freedom: the trace of the hat matrix, trace((XᵀX + λΩ)⁻¹ XᵀX).
 */
export function penalisedFit(X: readonly number[][], y: readonly number[], lambda: number, omega: readonly number[][] | null): { coef: number[]; df: number } {
  const p = X[0].length;
  const XtX = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const Xty = new Array<number>(p).fill(0);
  for (let i = 0; i < X.length; i++) {
    const r = X[i];
    for (let a = 0; a < p; a++) {
      Xty[a] += r[a] * y[i];
      for (let b = a; b < p; b++) XtX[a][b] += r[a] * r[b];
    }
  }
  for (let a = 0; a < p; a++) for (let b = 0; b < a; b++) XtX[a][b] = XtX[b][a];
  const G = XtX.map((row, a) => row.map((v, b) => v + (omega ? lambda * omega[a][b] : 0) + (a === b ? 1e-9 : 0)));
  const coef = solve(G, Xty);
  let df = 0;
  for (let j = 0; j < p; j++) df += solve(G, XtX.map((row) => row[j]))[j];
  return { coef, df };
}

/**
 * The roughness penalty ∫ f''(x)² dx over [lo, hi] for f = Σ βⱼ Nⱼ in the natural-spline basis, as a matrix Ω
 * with βᵀΩβ = ∫ f''². Smoothing splines minimise ‖y − f‖² + λ ∫ f''².
 */
export function naturalRoughness(knots: readonly number[], lo = 0, hi = 1, steps = 2000): number[][] {
  const K = knots.length;
  const last = knots[K - 1];
  const second = (x: number) => {
    const d2 = (k: number) => (6 * (Math.max(0, x - knots[k]) - Math.max(0, x - last))) / (last - knots[k]);
    const dLast = d2(K - 2);
    return [0, 0, ...Array.from({ length: K - 2 }, (_, k) => d2(k) - dLast)];
  };
  const omega = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  const h = (hi - lo) / steps;
  for (let i = 0; i < steps; i++) {
    const r = second(lo + (i + 0.5) * h);
    for (let a = 2; a < K; a++) for (let b = 2; b < K; b++) omega[a][b] += r[a] * r[b] * h;
  }
  return omega;
}

/* ------------------------------ Survival ------------------------------ */

export interface KMCurve {
  /** Distinct event times, ascending. */
  times: number[];
  /** Estimated survival just after each event time. */
  surv: number[];
  /** Number still at risk just before each event time. */
  atRisk: number[];
  /** Times at which subjects were censored (for tick marks). */
  censored: number[];
}

/**
 * Kaplan–Meier estimate: S(t) = ∏ over event times tᵢ ≤ t of (1 − dᵢ / nᵢ).
 * At a tied time, events are counted before censorings, so a subject censored at t is still at risk at t.
 */
export function kaplanMeier(times: readonly number[], events: readonly boolean[]): KMCurve {
  const order = times.map((_, i) => i).sort((a, b) => times[a] - times[b]);
  const out: KMCurve = { times: [], surv: [], atRisk: [], censored: [] };
  let atRisk = times.length;
  let s = 1;
  let i = 0;
  while (i < order.length) {
    const t = times[order[i]];
    let d = 0;
    let c = 0;
    while (i < order.length && times[order[i]] === t) {
      if (events[order[i]]) d++;
      else c++;
      i++;
    }
    if (d > 0) {
      s *= 1 - d / atRisk;
      out.times.push(t);
      out.surv.push(s);
      out.atRisk.push(atRisk);
    }
    for (let k = 0; k < c; k++) out.censored.push(t);
    atRisk -= d + c;
  }
  return out;
}

/** The Kaplan–Meier survival estimate at time t (a step function, continuous from the right). */
export function kmAt(curve: KMCurve, t: number): number {
  let s = 1;
  for (let i = 0; i < curve.times.length && curve.times[i] <= t; i++) s = curve.surv[i];
  return s;
}

/** Median survival: the first time the estimate drops to 0.5 or below, or null if it never does. */
export function kmMedian(curve: KMCurve): number | null {
  const i = curve.surv.findIndex((s) => s <= 0.5);
  return i < 0 ? null : curve.times[i];
}

/** Points for drawing the Kaplan–Meier step function from time 0 to `end`. */
export function kmSteps(curve: KMCurve, end: number): [number, number][] {
  const pts: [number, number][] = [[0, 1]];
  let s = 1;
  curve.times.forEach((t, i) => {
    if (t > end) return;
    pts.push([t, s], [t, curve.surv[i]]);
    s = curve.surv[i];
  });
  pts.push([end, s]);
  return pts;
}

/** Log-rank test comparing two groups' survival; the statistic is χ² with one degree of freedom under "no difference". */
export function logRank(
  a: { times: readonly number[]; events: readonly boolean[] },
  b: { times: readonly number[]; events: readonly boolean[] },
): { chi2: number; p: number; observedA: number; expectedA: number } {
  const all = [...a.times.map((t, i) => ({ t, e: a.events[i], g: 0 })), ...b.times.map((t, i) => ({ t, e: b.events[i], g: 1 }))].sort((x, y) => x.t - y.t);
  let nA = a.times.length;
  let nB = b.times.length;
  let O = 0;
  let E = 0;
  let V = 0;
  let i = 0;
  while (i < all.length) {
    const t = all[i].t;
    let dA = 0;
    let dB = 0;
    let cA = 0;
    let cB = 0;
    while (i < all.length && all[i].t === t) {
      const r = all[i];
      if (r.g === 0) {
        if (r.e) dA++;
        else cA++;
      } else if (r.e) dB++;
      else cB++;
      i++;
    }
    const d = dA + dB;
    const n = nA + nB;
    if (d > 0) {
      O += dA;
      E += (d * nA) / n;
      if (n > 1) V += (d * (nA / n) * (nB / n) * (n - d)) / (n - 1);
    }
    nA -= dA + cA;
    nB -= dB + cB;
  }
  const chi2 = V > 0 ? (O - E) ** 2 / V : 0;
  return { chi2, p: 2 * (1 - normCdf(Math.sqrt(chi2))), observedA: O, expectedA: E };
}
