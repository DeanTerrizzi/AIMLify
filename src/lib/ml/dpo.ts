/**
 * A toy for direct preference optimisation. One prompt has a handful of possible
 * responses, each with a true reward. The policy is a softmax over one logit per
 * response, starting at a reference policy, and it is trained on preference pairs
 * with the DPO or IPO loss.
 */
import { Random } from '@/lib/random';

export type PreferenceLoss = 'dpo' | 'ipo';
export type Labels = 'noisy' | 'deterministic';

export interface DPOTask {
  /** True reward of each response, from worst to best. */
  rewards: Float64Array;
  /** Log-probabilities under the reference policy. */
  refLogProbs: Float64Array;
}

export interface Pair {
  /** The preferred (chosen) response. */
  w: number;
  /** The rejected response. */
  l: number;
}

export interface DPOConfig {
  loss: PreferenceLoss;
  beta: number;
  lr: number;
}

export interface Policy {
  logits: Float64Array;
  /** Adam state. */
  m: Float64Array;
  v: Float64Array;
  t: number;
}

export interface DPOStats {
  loss: number;
  probs: Float64Array;
  expectedReward: number;
  /** KL(policy ‖ reference), in nats. */
  kl: number;
  /** Mean change in log-probability of the chosen responses, relative to the reference. */
  chosenShift: number;
  /** Mean change in log-probability of the rejected responses. */
  rejectedShift: number;
  /** Share of response pairs whose implicit rewards rank the truly better response higher. */
  rankAccuracy: number;
}

export const DPO_DEFAULTS = { responses: 10, rewardRange: 3, refSpread: 0.7, lr: 0.05 };

function logSoftmax(x: ArrayLike<number>): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < x.length; i++) max = Math.max(max, x[i]);
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += Math.exp(x[i] - max);
  const lse = max + Math.log(sum);
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] - lse;
  return out;
}

const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** log σ(z), computed stably. */
const logSigmoid = (z: number) => (z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z)));

/** Rewards evenly spaced from worst to best, and a reference policy that ignores them. */
export function dpoTask(rng: Random, responses = DPO_DEFAULTS.responses): DPOTask {
  const half = DPO_DEFAULTS.rewardRange / 2;
  const rewards = new Float64Array(responses);
  for (let k = 0; k < responses; k++) rewards[k] = -half + (DPO_DEFAULTS.rewardRange * k) / (responses - 1);
  const raw = new Float64Array(responses);
  for (let k = 0; k < responses; k++) raw[k] = rng.normal(0, DPO_DEFAULTS.refSpread);
  return { rewards, refLogProbs: logSoftmax(raw) };
}

function sampleFrom(logProbs: Float64Array, rng: Random): number {
  let u = rng.next();
  for (let k = 0; k < logProbs.length; k++) {
    u -= Math.exp(logProbs[k]);
    if (u < 0) return k;
  }
  return logProbs.length - 1;
}

/**
 * Pairs of different responses, both drawn from the reference policy, as in an offline
 * dataset. Noisy labels follow the Bradley–Terry model on the true rewards; deterministic
 * labels always prefer the better response.
 */
export function samplePairs(task: DPOTask, n: number, labels: Labels, rng: Random): Pair[] {
  const pairs: Pair[] = [];
  while (pairs.length < n) {
    const i = sampleFrom(task.refLogProbs, rng);
    const j = sampleFrom(task.refLogProbs, rng);
    if (i === j) continue;
    const pI = labels === 'deterministic' ? (task.rewards[i] > task.rewards[j] ? 1 : 0) : sigmoid(task.rewards[i] - task.rewards[j]);
    pairs.push(rng.next() < pI ? { w: i, l: j } : { w: j, l: i });
  }
  return pairs;
}

export function createPolicy(task: DPOTask): Policy {
  const k = task.refLogProbs.length;
  return { logits: Float64Array.from(task.refLogProbs), m: new Float64Array(k), v: new Float64Array(k), t: 0 };
}

/** The best policy for the KL-regularised objective: π* ∝ π_ref · exp(r / β). */
export function optimalPolicy(task: DPOTask, beta: number): Float64Array {
  const x = task.refLogProbs.map((lp, k) => lp + task.rewards[k] / beta);
  return logSoftmax(x).map(Math.exp);
}

/** Expected reward and KL from the reference for a set of probabilities. */
export function rewardAndKL(task: DPOTask, probs: Float64Array): { expectedReward: number; kl: number } {
  let expectedReward = 0;
  let kl = 0;
  for (let k = 0; k < probs.length; k++) {
    expectedReward += probs[k] * task.rewards[k];
    if (probs[k] > 0) kl += probs[k] * (Math.log(probs[k]) - task.refLogProbs[k]);
  }
  return { expectedReward, kl };
}

/** The loss averaged over the pairs, and its gradient with respect to the logits. */
export function preferenceLoss(policy: Policy, task: DPOTask, pairs: readonly Pair[], cfg: DPOConfig): { loss: number; grad: Float64Array; shift: Float64Array } {
  const logProbs = logSoftmax(policy.logits);
  const shift = logProbs.map((lp, k) => lp - task.refLogProbs[k]);
  const grad = new Float64Array(shift.length);
  let loss = 0;
  const target = 1 / (2 * cfg.beta);
  for (const { w, l } of pairs) {
    const h = shift[w] - shift[l];
    let g: number;
    if (cfg.loss === 'dpo') {
      loss -= logSigmoid(cfg.beta * h);
      g = -cfg.beta * sigmoid(-cfg.beta * h);
    } else {
      loss += (h - target) ** 2;
      g = 2 * (h - target);
    }
    // h depends on the logits only through logit[w] − logit[l]: the normalisers cancel.
    grad[w] += g;
    grad[l] -= g;
  }
  const n = Math.max(1, pairs.length);
  for (let k = 0; k < grad.length; k++) grad[k] /= n;
  return { loss: loss / n, grad, shift };
}

/** Statistics at the current policy, then one Adam step unless `train` is false. */
export function preferenceStep(policy: Policy, task: DPOTask, pairs: readonly Pair[], cfg: DPOConfig, train = true): DPOStats {
  const { loss, grad, shift } = preferenceLoss(policy, task, pairs, cfg);
  const probs = logSoftmax(policy.logits).map(Math.exp);
  const { expectedReward, kl } = rewardAndKL(task, probs);
  let chosenShift = 0;
  let rejectedShift = 0;
  for (const { w, l } of pairs) {
    chosenShift += shift[w];
    rejectedShift += shift[l];
  }
  const n = Math.max(1, pairs.length);
  let ranked = 0;
  let total = 0;
  for (let i = 0; i < shift.length; i++) {
    for (let j = i + 1; j < shift.length; j++) {
      total += 1;
      const better = task.rewards[j] > task.rewards[i] ? j : i;
      const worse = better === j ? i : j;
      if (shift[better] > shift[worse] + 1e-9) ranked += 1;
    }
  }
  if (train) {
    const b1 = 0.9;
    const b2 = 0.999;
    policy.t += 1;
    for (let k = 0; k < grad.length; k++) {
      policy.m[k] = b1 * policy.m[k] + (1 - b1) * grad[k];
      policy.v[k] = b2 * policy.v[k] + (1 - b2) * grad[k] * grad[k];
      const mHat = policy.m[k] / (1 - b1 ** policy.t);
      const vHat = policy.v[k] / (1 - b2 ** policy.t);
      policy.logits[k] -= (cfg.lr * mHat) / (Math.sqrt(vHat) + 1e-8);
    }
  }
  return { loss, probs, expectedReward, kl, chosenShift: chosenShift / n, rejectedShift: rejectedShift / n, rankAccuracy: ranked / total };
}
