/** Helpers behind the fairness and privacy labs. */
import type { Random } from '../random';

/* ------------------------------ Fairness ------------------------------ */

export interface GroupRates {
  n: number;
  /** Share of the group selected (predicted positive). */
  selection: number;
  /** True positive rate: share of actual positives selected. */
  tpr: number;
  /** False positive rate: share of actual negatives selected. */
  fpr: number;
  /** Positive predictive value: share of those selected who are actually positive (NaN if nobody is selected). */
  ppv: number;
  accuracy: number;
  /** Base rate: share of actual positives. */
  base: number;
}

/** Decision rates for one group when everyone with a score of at least t is selected. */
export function ratesAt(scores: readonly number[], labels: readonly number[], t: number): GroupRates {
  const n = scores.length;
  let pos = 0;
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < n; i++) {
    const selected = scores[i] >= t;
    if (labels[i]) {
      pos++;
      if (selected) tp++;
    } else if (selected) fp++;
  }
  const neg = n - pos;
  const chosen = tp + fp;
  return {
    n,
    selection: n ? chosen / n : NaN,
    tpr: pos ? tp / pos : NaN,
    fpr: neg ? fp / neg : NaN,
    ppv: chosen ? tp / chosen : NaN,
    accuracy: n ? (tp + neg - fp) / n : NaN,
    base: n ? pos / n : NaN,
  };
}

/** The highest threshold that selects at least a share `rate` of the scores (Infinity selects nobody). */
export function thresholdForSelection(scores: readonly number[], rate: number): number {
  const sorted = [...scores].sort((a, b) => b - a);
  const k = Math.ceil(rate * sorted.length - 1e-9);
  return k <= 0 || !sorted.length ? Infinity : sorted[Math.min(k, sorted.length) - 1];
}

/** The highest threshold whose true positive rate is at least `tpr`. */
export function thresholdForTpr(scores: readonly number[], labels: readonly number[], tpr: number): number {
  return thresholdForSelection(
    scores.filter((_, i) => labels[i]),
    tpr,
  );
}

/* ------------------------------ Differential privacy ------------------------------ */

/** A draw from the Laplace distribution with mean 0 and scale b, by inverting its CDF. */
export function laplace(r: Random, b: number): number {
  const u = r.next() - 0.5;
  return -b * Math.sign(u) * Math.log(Math.max(1e-300, 1 - 2 * Math.abs(u)));
}

/** Laplace density with mean mu and scale b. */
export const laplacePdf = (x: number, mu: number, b: number) => Math.exp(-Math.abs(x - mu) / b) / (2 * b);

/** Half-width that holds 95% of Laplace noise with scale b: P(|X| > t) = exp(−t / b), so t = b ln 20. */
export const laplace95 = (b: number) => b * Math.log(20);

/**
 * Randomised response: answer truthfully with probability p, otherwise answer with a fair coin.
 * It is ε-differentially private for p = tanh(ε / 2), that is ε = ln((1 + p) / (1 − p)).
 */
export const rrTruthProb = (eps: number) => Math.tanh(eps / 2);

export const rrEpsilon = (p: number) => Math.log((1 + p) / (1 - p));

/** Unbiased estimate of the true "yes" share from the reported "yes" share under randomised response. */
export const rrEstimate = (yesShare: number, p: number) => (yesShare - (1 - p) / 2) / p;

/** Standard deviation of that estimate with n respondents at privacy level ε: 1 / (2 √n sinh(ε / 2)). */
export const rrEstimateSd = (n: number, eps: number) => 1 / (2 * Math.sqrt(n) * Math.sinh(eps / 2));
