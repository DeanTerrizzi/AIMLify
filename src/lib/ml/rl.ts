/** Reinforcement learning behind the labs: tabular Q-learning on a gridworld, and multi-armed bandits. */
import { Random } from '../random';

/* -------------------------------- Gridworld --------------------------------- */

export interface Grid {
  w: number;
  h: number;
  walls: number[];
  pits: number[];
  goal: number;
  start: number;
}

export const GRIDS: Record<string, Grid> = {
  'cliff walk': { w: 8, h: 4, walls: [], pits: [25, 26, 27, 28, 29, 30], goal: 31, start: 24 },
  maze: { w: 6, h: 6, walls: [7, 8, 9, 13, 21, 22, 27, 28, 31], pits: [16], goal: 35, start: 0 },
  'open field': { w: 6, h: 5, walls: [14, 15], pits: [10], goal: 29, start: 0 },
};

export const ACTIONS: Array<[number, number]> = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];
export const ACTION_ARROWS = ['↑', '→', '↓', '←'];

export function step(g: Grid, s: number, a: number): { next: number; reward: number; done: boolean } {
  const x = s % g.w;
  const y = Math.floor(s / g.w);
  const nx = x + ACTIONS[a][0];
  const ny = y + ACTIONS[a][1];
  let next = s;
  if (nx >= 0 && nx < g.w && ny >= 0 && ny < g.h && !g.walls.includes(ny * g.w + nx)) next = ny * g.w + nx;
  if (g.pits.includes(next)) return { next: g.start, reward: -100, done: true };
  if (next === g.goal) return { next, reward: 10, done: true };
  return { next, reward: -1, done: false };
}

export interface QResult {
  Q: number[][];
  returns: number[];
}

/** Tabular Q-learning with an ε-greedy behaviour policy. */
export function qLearning(g: Grid, episodes: number, opts: { alpha: number; gamma: number; epsilon: number; rng: Random; Q?: number[][] }): QResult {
  const Q = opts.Q ?? Array.from({ length: g.w * g.h }, () => [0, 0, 0, 0]);
  const returns: number[] = [];
  for (let e = 0; e < episodes; e++) {
    let s = g.start;
    let total = 0;
    for (let t = 0; t < 200; t++) {
      const a = opts.rng.next() < opts.epsilon ? opts.rng.int(0, 3) : argmax(Q[s], opts.rng);
      const { next, reward, done } = step(g, s, a);
      const target = reward + (done ? 0 : opts.gamma * Math.max(...Q[next]));
      Q[s][a] += opts.alpha * (target - Q[s][a]);
      total += reward;
      s = next;
      if (done) break;
    }
    returns.push(total);
  }
  return { Q, returns };
}

/** Index of the largest value, breaking ties at random. */
export function argmax(xs: readonly number[], rng?: Random): number {
  const m = Math.max(...xs);
  const best = xs.map((v, i) => (v === m ? i : -1)).filter((i) => i >= 0);
  return rng ? rng.choice(best) : best[0];
}

/** The greedy path from the start (stops at the goal, a pit, a loop or 100 steps). */
export function greedyPath(g: Grid, Q: number[][]): number[] {
  const path = [g.start];
  let s = g.start;
  const seen = new Set([s]);
  for (let t = 0; t < 100; t++) {
    const { next, done } = step(g, s, argmax(Q[s]));
    if (done && next === g.start) break;
    path.push(next);
    if (done || seen.has(next)) break;
    seen.add(next);
    s = next;
  }
  return path;
}

/* ---------------------------------- Bandits --------------------------------- */

export type BanditStrategy = 'greedy' | 'epsilon' | 'ucb' | 'thompson';

export const BANDIT_LABELS: Record<BanditStrategy, string> = { greedy: 'Greedy', epsilon: 'ε-greedy', ucb: 'UCB1', thompson: 'Thompson sampling' };

function betaSample(rng: Random, a: number, b: number): number {
  const x = rng.gamma(a);
  const y = rng.gamma(b);
  return x / (x + y);
}

/** Bernoulli bandit run. Returns cumulative regret after each pull and how often each arm was pulled. */
export function runBandit(means: readonly number[], steps: number, strategy: BanditStrategy, rng: Random, epsilon = 0.1): { regret: number[]; pulls: number[] } {
  const k = means.length;
  const pulls = new Array(k).fill(0);
  const wins = new Array(k).fill(0);
  const best = Math.max(...means);
  const regret: number[] = [];
  let cum = 0;
  for (let t = 1; t <= steps; t++) {
    let arm: number;
    if (strategy === 'thompson') {
      arm = argmax(
        means.map((_, i) => betaSample(rng, 1 + wins[i], 1 + pulls[i] - wins[i])),
        rng,
      );
    } else if (strategy === 'ucb') {
      const untried = pulls.findIndex((p) => p === 0);
      arm = untried >= 0 ? untried : argmax(pulls.map((p, i) => wins[i] / p + Math.sqrt((2 * Math.log(t)) / p)));
    } else {
      const explore = strategy === 'epsilon' && rng.next() < epsilon;
      const untried = pulls.findIndex((p) => p === 0);
      arm = explore ? rng.int(0, k - 1) : untried >= 0 ? untried : argmax(pulls.map((p, i) => wins[i] / p), rng);
    }
    pulls[arm]++;
    wins[arm] += rng.next() < means[arm] ? 1 : 0;
    cum += best - means[arm];
    regret.push(cum);
  }
  return { regret, pulls };
}
