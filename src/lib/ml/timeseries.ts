/** Forecasting maths behind the forecasting lab: synthetic series, exponential smoothing with prediction intervals, and accuracy measures. */
import { Random } from '../random';

export type SeriesKind = 'seasonal' | 'level' | 'walk';

/** A synthetic monthly series: trend plus yearly seasonality, a flat level, or a random walk. */
export function makeSeries(kind: SeriesKind, n: number, noise: number, rng: Random, m = 12): number[] {
  const y: number[] = [];
  let walk = 100;
  for (let t = 0; t < n; t++) {
    if (kind === 'seasonal') {
      const season = 12 * Math.sin((2 * Math.PI * t) / m) + 5 * Math.cos((4 * Math.PI * t) / m);
      y.push(100 + 0.8 * t + season + rng.normal(0, noise));
    } else if (kind === 'level') {
      y.push(100 + rng.normal(0, 2 * noise));
    } else {
      walk += rng.normal(0, noise);
      y.push(walk);
    }
  }
  return y;
}

export type ForecastMethod = 'naive' | 'snaive' | 'ses' | 'holt' | 'hw';

/** Smoothing weights in the familiar component form, each between 0 and 1. */
export interface SmoothingParams {
  alpha: number;
  beta: number;
  gamma: number;
}

export interface Forecast {
  /** One-step-ahead forecasts over the training data (NaN before the method can forecast). */
  fitted: number[];
  forecast: number[];
  lower: number[];
  upper: number[];
  /** Standard deviation of the one-step errors. */
  sigma: number;
  /** Sum of squared one-step errors. */
  sse: number;
}

const mean = (xs: readonly number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;

/**
 * Forecast `h` steps ahead with a baseline or an exponential-smoothing method, with prediction
 * intervals at ±z standard deviations (z = 1.2816 gives 80%). Smoothing runs in error-correction
 * form (level += trend + α·e, trend += β·e, season += γ·e, with β = α·β* and γ = (1 − α)·γ* from the
 * component-form weights), so the forecast variance at horizon k is σ²(1 + Σ_{j<k} c_j²) with
 * c_j = α + βj + γ·[j mod m = 0]: the standard result for these models.
 */
export function forecast(y: readonly number[], method: ForecastMethod, p: SmoothingParams, h: number, m = 12, z = 1.2816): Forecast {
  const n = y.length;
  const fitted = new Array<number>(n).fill(NaN);
  let point: number[];
  let psi: (j: number) => number;

  if (method === 'naive') {
    for (let t = 1; t < n; t++) fitted[t] = y[t - 1];
    point = Array.from({ length: h }, () => y[n - 1]);
    psi = () => 1;
  } else if (method === 'snaive') {
    for (let t = m; t < n; t++) fitted[t] = y[t - m];
    point = Array.from({ length: h }, (_, i) => y[n - m + (i % m)]);
    psi = (j) => (j % m === 0 ? 1 : 0);
  } else {
    const alpha = p.alpha;
    const beta = method === 'ses' ? 0 : alpha * p.beta;
    const gamma = method === 'hw' ? (1 - alpha) * p.gamma : 0;
    const season = new Array<number>(m).fill(0);
    let level: number;
    let trend = 0;
    let start: number;
    if (method === 'ses') {
      level = y[0];
      start = 1;
    } else if (method === 'holt') {
      level = y[1];
      trend = y[1] - y[0];
      start = 2;
    } else {
      // Classical start: the first two seasons give the trend; the first season, detrended, gives the pattern.
      const first = mean(y.slice(0, m));
      trend = (mean(y.slice(m, 2 * m)) - first) / m;
      for (let i = 0; i < m; i++) season[i] = y[i] - (first + trend * (i - (m - 1) / 2));
      level = first + (trend * (m - 1)) / 2;
      start = m;
    }
    for (let t = start; t < n; t++) {
      const s = t % m;
      const yhat = level + trend + season[s];
      fitted[t] = yhat;
      const e = y[t] - yhat;
      level = level + trend + alpha * e;
      trend += beta * e;
      season[s] += gamma * e;
    }
    point = Array.from({ length: h }, (_, i) => level + (i + 1) * trend + season[(n + i) % m]);
    psi = (j) => alpha + beta * j + (j % m === 0 ? gamma : 0);
  }

  let sse = 0;
  let count = 0;
  for (let t = 0; t < n; t++) {
    if (Number.isNaN(fitted[t])) continue;
    sse += (y[t] - fitted[t]) ** 2;
    count++;
  }
  const sigma = count ? Math.sqrt(sse / count) : 0;
  const lower: number[] = [];
  const upper: number[] = [];
  let sumPsi2 = 0;
  for (let k = 1; k <= h; k++) {
    if (k > 1) sumPsi2 += psi(k - 1) ** 2;
    const half = z * sigma * Math.sqrt(1 + sumPsi2);
    lower.push(point[k - 1] - half);
    upper.push(point[k - 1] + half);
  }
  return { fitted, forecast: point, lower, upper, sigma, sse };
}

/** Grid search for the smoothing weights with the lowest in-sample one-step squared error. */
export function fitSmoothing(y: readonly number[], method: ForecastMethod, m = 12): SmoothingParams {
  const grid = (lo: number, hi: number, step: number) => Array.from({ length: Math.round((hi - lo) / step) + 1 }, (_, i) => Math.round((lo + i * step) * 100) / 100);
  const alphas = method === 'ses' || method === 'holt' || method === 'hw' ? grid(0.05, 1, 0.05) : [1];
  const betas = method === 'holt' || method === 'hw' ? grid(0, 1, 0.1) : [0];
  const gammas = method === 'hw' ? grid(0, 1, 0.1) : [0];
  let best: SmoothingParams = { alpha: alphas[0], beta: betas[0], gamma: gammas[0] };
  let bestSse = Infinity;
  for (const alpha of alphas)
    for (const beta of betas)
      for (const gamma of gammas) {
        const { sse } = forecast(y, method, { alpha, beta, gamma }, 1, m);
        if (sse < bestSse - 1e-12) {
          bestSse = sse;
          best = { alpha, beta, gamma };
        }
      }
  return best;
}

export function mae(actual: readonly number[], predicted: readonly number[]): number {
  return mean(actual.map((a, i) => Math.abs(a - predicted[i])));
}

/** MASE denominator: the in-sample mean absolute error of the seasonal naive forecast. */
export function maseScale(train: readonly number[], m = 12): number {
  const errs: number[] = [];
  for (let t = m; t < train.length; t++) errs.push(Math.abs(train[t] - train[t - m]));
  return mean(errs);
}

/** Fraction of actual values that fall inside their intervals. */
export function coverage(actual: readonly number[], lower: readonly number[], upper: readonly number[]): number {
  return mean(actual.map((a, i) => (a >= lower[i] && a <= upper[i] ? 1 : 0)));
}
