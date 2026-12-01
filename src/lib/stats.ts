/** Small, dependency-free statistics helpers used by the labs and tests. */

export function sum(xs: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s;
}

export function mean(xs: ArrayLike<number>): number {
  return xs.length ? sum(xs) / xs.length : NaN;
}

/** Sample variance (ddof = 1 by default). */
export function variance(xs: ArrayLike<number>, ddof = 1): number {
  const n = xs.length;
  if (n - ddof <= 0) return NaN;
  const m = mean(xs);
  let s = 0;
  for (let i = 0; i < n; i++) s += (xs[i] - m) ** 2;
  return s / (n - ddof);
}

export function std(xs: ArrayLike<number>, ddof = 1): number {
  return Math.sqrt(variance(xs, ddof));
}

export function skewness(xs: ArrayLike<number>): number {
  const n = xs.length;
  const m = mean(xs);
  let m2 = 0;
  let m3 = 0;
  for (let i = 0; i < n; i++) {
    const d = xs[i] - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n;
  m3 /= n;
  return m3 / Math.pow(m2, 1.5);
}

/** Excess kurtosis (normal = 0). */
export function excessKurtosis(xs: ArrayLike<number>): number {
  const n = xs.length;
  const m = mean(xs);
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = xs[i] - m;
    m2 += d * d;
    m4 += d ** 4;
  }
  m2 /= n;
  m4 /= n;
  return m4 / (m2 * m2) - 3;
}

/** Quantile with linear interpolation (type 7, as in NumPy's default). */
export function quantile(xs: ArrayLike<number>, q: number, sorted = false): number {
  const a = sorted ? Array.from(xs) : Array.from(xs).sort((x, y) => x - y);
  if (!a.length) return NaN;
  const pos = (a.length - 1) * Math.min(1, Math.max(0, q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

export interface Bin {
  x0: number;
  x1: number;
  count: number;
  /** count / (n * width): integrates to 1 across bins. */
  density: number;
}

export function histogram(xs: ArrayLike<number>, bins = 30, range?: [number, number]): Bin[] {
  const n = xs.length;
  let lo = range?.[0] ?? Infinity;
  let hi = range?.[1] ?? -Infinity;
  if (!range) {
    for (let i = 0; i < n; i++) {
      if (xs[i] < lo) lo = xs[i];
      if (xs[i] > hi) hi = xs[i];
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (hi === lo) {
    hi = lo + 1;
    lo = lo - 1;
  }
  const width = (hi - lo) / bins;
  const counts = new Array<number>(bins).fill(0);
  let inRange = 0;
  for (let i = 0; i < n; i++) {
    const v = xs[i];
    if (v < lo || v > hi) continue;
    let k = Math.floor((v - lo) / width);
    if (k >= bins) k = bins - 1;
    counts[k]++;
    inRange++;
  }
  const total = Math.max(1, range ? n : inRange);
  return counts.map((count, k) => ({
    x0: lo + k * width,
    x1: lo + (k + 1) * width,
    count,
    density: count / (total * width),
  }));
}

export function covariance(xs: ArrayLike<number>, ys: ArrayLike<number>, ddof = 1): number {
  const n = Math.min(xs.length, ys.length);
  const mx = mean(xs);
  const my = mean(ys);
  let s = 0;
  for (let i = 0; i < n; i++) s += (xs[i] - mx) * (ys[i] - my);
  return s / (n - ddof);
}

export function correlation(xs: ArrayLike<number>, ys: ArrayLike<number>): number {
  return covariance(xs, ys) / (std(xs) * std(ys));
}

export interface Regression {
  alpha: number;
  beta: number;
  r2: number;
  /** Standard error of beta. */
  seBeta: number;
  seAlpha: number;
  residualStd: number;
  n: number;
}

/** Ordinary least squares y = alpha + beta * x. */
export function linearRegression(xs: ArrayLike<number>, ys: ArrayLike<number>): Regression {
  const n = Math.min(xs.length, ys.length);
  const mx = mean(xs);
  const my = mean(ys);
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const beta = sxy / sxx;
  const alpha = my - beta * mx;
  let sse = 0;
  for (let i = 0; i < n; i++) sse += (ys[i] - alpha - beta * xs[i]) ** 2;
  const residualVar = sse / Math.max(1, n - 2);
  return {
    alpha,
    beta,
    r2: syy > 0 ? 1 - sse / syy : 0,
    seBeta: Math.sqrt(residualVar / sxx),
    seAlpha: Math.sqrt(residualVar * (1 / n + (mx * mx) / sxx)),
    residualStd: Math.sqrt(residualVar),
    n,
  };
}

/** Sample autocorrelation at a given lag. */
export function autocorrelation(xs: ArrayLike<number>, lag: number): number {
  const n = xs.length;
  const m = mean(xs);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const d = xs[i] - m;
    den += d * d;
    if (i >= lag) num += d * (xs[i - lag] - m);
  }
  return num / den;
}

export function acf(xs: ArrayLike<number>, maxLag: number): number[] {
  const out: number[] = [];
  for (let k = 1; k <= maxLag; k++) out.push(autocorrelation(xs, k));
  return out;
}

export function cumsum(xs: ArrayLike<number>, start = 0): number[] {
  const out = new Array<number>(xs.length);
  let s = start;
  for (let i = 0; i < xs.length; i++) {
    s += xs[i];
    out[i] = s;
  }
  return out;
}

/** Largest peak-to-trough decline of an equity curve, as a positive fraction. */
export function maxDrawdown(equity: ArrayLike<number>): number {
  let peak = -Infinity;
  let mdd = 0;
  for (let i = 0; i < equity.length; i++) {
    if (equity[i] > peak) peak = equity[i];
    const dd = (peak - equity[i]) / peak;
    if (dd > mdd) mdd = dd;
  }
  return mdd;
}

export function drawdownSeries(equity: ArrayLike<number>): number[] {
  let peak = -Infinity;
  const out: number[] = [];
  for (let i = 0; i < equity.length; i++) {
    if (equity[i] > peak) peak = equity[i];
    out.push(equity[i] / peak - 1);
  }
  return out;
}

/** Annualised Sharpe ratio of periodic (excess) returns. */
export function sharpe(returns: ArrayLike<number>, periodsPerYear = 252): number {
  const s = std(returns);
  return s > 0 ? (mean(returns) / s) * Math.sqrt(periodsPerYear) : 0;
}

export function linspace(a: number, b: number, n: number): number[] {
  if (n <= 1) return [a];
  const out = new Array<number>(n);
  const h = (b - a) / (n - 1);
  for (let i = 0; i < n; i++) out[i] = a + i * h;
  return out;
}

export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

/* ------------------------- The normal distribution ------------------------- */

const SQRT_2PI = Math.sqrt(2 * Math.PI);

export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / SQRT_2PI;
}

/**
 * Standard normal CDF — Hart's double-precision algorithm (as presented by G. West, 2005).
 * Accurate to ~1e-14 across the real line.
 */
export function normCdf(x: number): number {
  const z = Math.abs(x);
  let c: number;
  if (z > 37) {
    c = 0;
  } else {
    const e = Math.exp(-(z * z) / 2);
    if (z < 7.07106781186547) {
      let n = 3.52624965998911e-2 * z + 0.700383064443688;
      n = n * z + 6.37396220353165;
      n = n * z + 33.912866078383;
      n = n * z + 112.079291497871;
      n = n * z + 221.213596169931;
      n = n * z + 220.206867912376;
      let d = 8.83883476483184e-2 * z + 1.75566716318264;
      d = d * z + 16.064177579207;
      d = d * z + 86.7807322029461;
      d = d * z + 296.564248779674;
      d = d * z + 637.333633378831;
      d = d * z + 793.826512519948;
      d = d * z + 440.413735824752;
      c = (e * n) / d;
    } else {
      let b = z + 0.65;
      b = z + 4 / b;
      b = z + 3 / b;
      b = z + 2 / b;
      b = z + 1 / b;
      c = e / b / 2.506628274631;
    }
  }
  return x > 0 ? 1 - c : c;
}

/** Inverse standard normal CDF (Acklam's rational approximation + one Halley refinement). */
export function normInv(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pLow = 0.02425;
  let x: number;
  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - pLow) {
    const q = p - 0.5;
    const r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  // One step of Halley's method using the accurate CDF.
  const e = normCdf(x) - p;
  const u = e * SQRT_2PI * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}
