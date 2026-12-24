/**
 * Sampling many answers and choosing one: the chance of ending up right with majority voting, with a verifier
 * that passes or fails each answer, and with both. A wrong sample gives one of WRONG_ANSWERS different answers,
 * and one of those is a common mistake that the model makes more often than the others.
 */
import { Random } from '../random';

export const WRONG_ANSWERS = 5;

/** Chance that at least one of n samples is right. */
export const coverage = (p: number, n: number) => 1 - (1 - p) ** n;

export interface Verifier {
  /** Chance of passing a right answer. */
  accepts: number;
  /** Chance of passing a wrong one. */
  fooled: number;
}

/** Best-of-n: a random one of the samples that pass, or of all of them if none does. */
export function bestOfN(p: number, v: Verifier, n: number): number {
  const good = p * v.accepts;
  const bad = (1 - p) * v.fooled;
  const fail = 1 - good - bad;
  const precision = good + bad > 0 ? good / (good + bad) : 0;
  const failRight = fail > 0 ? (p * (1 - v.accepts)) / fail : 0;
  return (1 - fail ** n) * precision + fail ** n * failRight;
}

/** Where best-of-n ends up as n grows: the verifier's precision on this question. */
export function ceiling(p: number, v: Verifier): number {
  const good = p * v.accepts;
  const bad = (1 - p) * v.fooled;
  return good + bad > 0 ? good / (good + bad) : p;
}

/**
 * Success rates of a set of questions with a given average: all the same, or spread out (a beta distribution) so
 * that some are nearly hopeless and others nearly certain.
 */
export function questionRates(average: number, mixed: boolean, count: number, r: Random): Float64Array {
  if (!mixed) return new Float64Array(count).fill(average);
  return Float64Array.from({ length: count }, () => {
    const a = r.gamma(1.2 * average);
    const b = r.gamma(1.2 * (1 - average));
    return a + b > 0 ? a / (a + b) : average;
  });
}

/** The verifier's verdict on each possible answer to one question, when it treats the same answer the same way every time. */
export type Verdicts = readonly boolean[];

export const drawVerdicts = (v: Verifier, r: Random): Verdicts => Array.from({ length: WRONG_ANSWERS + 1 }, (_, a) => r.next() < (a === 0 ? v.accepts : v.fooled));

export interface Sample {
  /** 0 is the right answer, and 1 to WRONG_ANSWERS are wrong ones, starting with the common mistake. */
  answer: number;
  passed: boolean;
}

/** `common` is the share of wrong samples that make the same mistake. Without fixed verdicts, each sample is judged afresh. */
export function drawSample(p: number, common: number, v: Verifier, r: Random, verdicts?: Verdicts): Sample {
  let answer = 0;
  if (r.next() >= p) answer = r.next() < common ? 1 : r.int(2, WRONG_ANSWERS);
  const fresh = r.next() < (answer === 0 ? v.accepts : v.fooled);
  return { answer, passed: verdicts ? verdicts[answer] : fresh };
}

export interface Tally {
  votes: number[];
  passed: number[];
}

export function tally(samples: readonly Sample[]): Tally {
  const t: Tally = { votes: new Array<number>(WRONG_ANSWERS + 1).fill(0), passed: new Array<number>(WRONG_ANSWERS + 1).fill(0) };
  for (const s of samples) {
    t.votes[s.answer]++;
    if (s.passed) t.passed[s.answer]++;
  }
  return t;
}

const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);

/** The chance that voting picks the right answer: 1 if it leads alone, and split evenly on ties. */
export function voteCredit(votes: readonly number[]): number {
  const top = Math.max(...votes);
  return votes[0] < top ? 0 : 1 / votes.filter((v) => v === top).length;
}

export interface Credits {
  /** Majority vote over every sample. */
  vote: number;
  /** A random sample among those that pass. */
  best: number;
  /** Majority vote among those that pass. */
  both: number;
}

/** The chance that each method picks the right answer from these samples. If nothing passes, all samples count. */
export function credits(t: Tally): Credits {
  const pool = sum(t.passed) > 0 ? t.passed : t.votes;
  return { vote: voteCredit(t.votes), best: pool[0] / sum(pool), both: voteCredit(pool) };
}

export interface Setup {
  verifier: Verifier;
  common: number;
  /** Whether the same answer to a question always gets the same verdict, as with unit tests, or each sample is judged afresh. */
  repeated: boolean;
}

/** Accuracy of each method at each sample count in `ns` (ascending), averaged over questions with these success rates. */
export function simulate(rates: ArrayLike<number>, setup: Setup, ns: readonly number[], r: Random): Record<keyof Credits, number[]> {
  const out = { vote: ns.map(() => 0), best: ns.map(() => 0), both: ns.map(() => 0) };
  for (let q = 0; q < rates.length; q++) {
    const verdicts = drawVerdicts(setup.verifier, r);
    const t = tally([]);
    let drawn = 0;
    ns.forEach((n, i) => {
      for (; drawn < n; drawn++) {
        const s = drawSample(rates[q], setup.common, setup.verifier, r, setup.repeated ? verdicts : undefined);
        t.votes[s.answer]++;
        if (s.passed) t.passed[s.answer]++;
      }
      const c = credits(t);
      out.vote[i] += c.vote / rates.length;
      out.best[i] += c.best / rates.length;
      out.both[i] += c.both / rates.length;
    });
  }
  return out;
}

/** Average of a per-question quantity over a set of questions. */
export function average(rates: ArrayLike<number>, f: (p: number) => number): number {
  let s = 0;
  for (let i = 0; i < rates.length; i++) s += f(rates[i]);
  return s / rates.length;
}
