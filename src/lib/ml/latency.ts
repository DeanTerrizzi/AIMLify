import { Random } from '@/lib/random';
import { normCdf } from '@/lib/stats';

/*
 * A toy model of response times for the tail-latency lab. One backend call usually takes about 10 ms
 * (a log-normal body), but with a small probability it hits a hiccup, such as a garbage-collection pause,
 * a queue behind an expensive request or a background compaction, that adds a few hundred milliseconds.
 * A user request fans out to many backends and waits for the slowest.
 */

export const BODY_MEDIAN = 10;
export const BODY_SIGMA = 0.35;
export const HICCUP_MEDIAN = 250;
export const HICCUP_SIGMA = 0.6;
/** The target used to call a request slow, in milliseconds. */
export const SLOW_MS = 50;

/** Latency of one backend call, in milliseconds. */
export function callLatency(rng: Random, hiccupRate: number): number {
  const body = BODY_MEDIAN * Math.exp(BODY_SIGMA * rng.normal());
  return rng.next() < hiccupRate ? body + HICCUP_MEDIAN * Math.exp(HICCUP_SIGMA * rng.normal()) : body;
}

/**
 * Latency of a call hedged after `hedgeAfter` ms: if the first replica hasn't answered by then, a backup
 * request goes to a second replica and the earlier answer wins. `null` turns hedging off.
 */
export function hedgedLatency(rng: Random, hiccupRate: number, hedgeAfter: number | null): { latency: number; backup: boolean } {
  const first = callLatency(rng, hiccupRate);
  if (hedgeAfter === null || first <= hedgeAfter) return { latency: first, backup: false };
  return { latency: Math.min(first, hedgeAfter + callLatency(rng, hiccupRate)), backup: true };
}

/** P(one unhedged call takes longer than `t` ms), computed exactly (up to quadrature error) from the model. */
export function callSlowProb(t: number, hiccupRate: number): number {
  if (t <= 0) return 1;
  const mu = Math.log(BODY_MEDIAN);
  const bodyAbove = (x: number) => normCdf(-(Math.log(x) - mu) / BODY_SIGMA);
  const hiccupAbove = (x: number) => (x <= 0 ? 1 : normCdf(-(Math.log(x) - Math.log(HICCUP_MEDIAN)) / HICCUP_SIGMA));
  // P(body + hiccup > t) = P(body >= t) + integral over body values b < t of P(hiccup > t - b),
  // integrated over u = log(b) with Simpson's rule.
  const lo = mu - 9 * BODY_SIGMA;
  const hi = Math.min(Math.log(t), mu + 9 * BODY_SIGMA);
  let withHiccup = bodyAbove(t);
  if (hi > lo) {
    const steps = 400;
    const h = (hi - lo) / steps;
    let sum = 0;
    for (let i = 0; i <= steps; i++) {
      const u = lo + i * h;
      const z = (u - mu) / BODY_SIGMA;
      const f = (Math.exp(-0.5 * z * z) / (BODY_SIGMA * Math.sqrt(2 * Math.PI))) * hiccupAbove(t - Math.exp(u));
      sum += (i === 0 || i === steps ? 1 : i % 2 ? 4 : 2) * f;
    }
    withHiccup += (sum * h) / 3;
  }
  return (1 - hiccupRate) * bodyAbove(t) + hiccupRate * Math.min(1, withHiccup);
}

/**
 * P(a call takes longer than `t` ms) when hedged after `hedgeAfter` ms. The call takes min(first, delay + backup),
 * so it is slow only if the first replica is slower than t and the backup slower than t - delay.
 */
export function slowCallProb(t: number, hiccupRate: number, hedgeAfter: number | null): number {
  const first = callSlowProb(t, hiccupRate);
  if (hedgeAfter === null || hedgeAfter >= t) return first;
  return first * callSlowProb(t - hedgeAfter, hiccupRate);
}

/** The q-th percentile (0–100) of an ascending array, interpolating between ranks like NumPy's default. */
export function percentileSorted(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (n === 0) return NaN;
  const pos = (q / 100) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function shareAbove(xs: ArrayLike<number>, threshold: number): number {
  let count = 0;
  for (let i = 0; i < xs.length; i++) if (xs[i] > threshold) count++;
  return xs.length ? count / xs.length : 0;
}

/** Probability that at least one of `n` independent calls is slow, when each is slow with probability `p`. */
export function anySlow(p: number, n: number): number {
  return 1 - Math.pow(1 - p, n);
}

export interface FanoutResult {
  /** Latencies of single backend calls, sorted ascending. */
  calls: Float64Array;
  /** Latencies of user requests (the slowest of each request's calls), sorted ascending. */
  requests: Float64Array;
  /** Share of backend calls that sent a backup request. */
  backupShare: number;
  /** Share of single calls slower than SLOW_MS, with and without hedging, from the same random numbers. */
  callSlow: number;
  callSlowUnhedged: number;
}

/**
 * Simulates `requests` user requests that each fan out to `fanout` backends, plus a larger sample of single
 * calls (for smooth single-call statistics). The same seed always gives the same numbers.
 */
export function simulateFanout(requests: number, fanout: number, hiccupRate: number, hedgeAfter: number | null, seed: number, singleCalls = 40000): FanoutResult {
  const rng = new Random(seed);
  const user = new Float64Array(requests);
  let backups = 0;
  for (let r = 0; r < requests; r++) {
    let slowest = 0;
    for (let i = 0; i < fanout; i++) {
      const call = hedgedLatency(rng, hiccupRate, hedgeAfter);
      if (call.backup) backups++;
      if (call.latency > slowest) slowest = call.latency;
    }
    user[r] = slowest;
  }
  // Single calls: draw the first attempt and a would-be backup for every call, so hedged and unhedged
  // statistics share their random numbers.
  const calls = new Float64Array(singleCalls);
  let slow = 0;
  let slowUnhedged = 0;
  const callRng = new Random(seed + 7919);
  for (let i = 0; i < singleCalls; i++) {
    const first = callLatency(callRng, hiccupRate);
    const second = callLatency(callRng, hiccupRate);
    const latency = hedgeAfter !== null && first > hedgeAfter ? Math.min(first, hedgeAfter + second) : first;
    calls[i] = latency;
    if (latency > SLOW_MS) slow++;
    if (first > SLOW_MS) slowUnhedged++;
  }
  user.sort();
  calls.sort();
  return {
    calls,
    requests: user,
    backupShare: requests * fanout ? backups / (requests * fanout) : 0,
    callSlow: slow / singleCalls,
    callSlowUnhedged: slowUnhedged / singleCalls,
  };
}
