/**
 * Trusted monitoring from AI control, with normally distributed suspicion scores. A trusted monitor scores every
 * output. People audit the most suspicious ones, the next most suspicious are replaced by a trusted model's
 * answer, and the rest go out. The game ends at the first attack that is audited (caught) or goes out (harm); a
 * replaced attack does nothing, and the attacker tries again.
 */
import { Random } from '../random';
import { normCdf, normInv, normPdf } from '../stats';

export interface Protocol {
  /** How far the monitor's scores for attacks sit above those for honest outputs, in standard deviations. */
  skill: number;
  /** Shares of honest outputs that are audited, and that are replaced by the trusted model's answer. */
  audit: number;
  defer: number;
}

export interface Attacker {
  /** How many chances the attacker weighs up before each attack. It takes the one it thinks looks least suspicious. */
  chances: number;
  /** Correlation between its guess and the monitor's real score: 0 is blind, and 1 knows the score exactly. */
  foresight: number;
}
export const ANY_TIME: Attacker = { chances: 1, foresight: 0 };

export const auditLine = (p: Protocol) => normInv(1 - p.audit);
export const deferLine = (p: Protocol) => normInv(1 - p.audit - p.defer);

const GRID = 160;
const REACH = 6;

/** Chance that an attack's suspicion score is above `x`. */
export function attackAbove(x: number, skill: number, attacker: Attacker): number {
  const { chances: k, foresight: f } = attacker;
  if (k <= 1 || f <= 0) return 1 - normCdf(x - skill);
  if (f >= 1) return (1 - normCdf(x - skill)) ** k;
  // Average over the least suspicious of k guesses; the real score follows the guess with correlation f.
  const h = (2 * REACH) / GRID;
  const rest = Math.sqrt(1 - f * f);
  let s = 0;
  for (let i = 0; i < GRID; i++) {
    const m = -REACH + (i + 0.5) * h;
    s += k * normPdf(m) * (1 - normCdf(m)) ** (k - 1) * normCdf((skill + f * m - x) / rest) * h;
  }
  return s;
}

/** What happens to one attack: the chances that it is audited, replaced or goes out. */
export function attackFate(p: Protocol, attacker: Attacker): { caught: number; replaced: number; out: number } {
  const caught = p.audit > 0 ? attackAbove(auditLine(p), p.skill, attacker) : 0;
  const stopped = p.audit + p.defer > 0 ? attackAbove(deferLine(p), p.skill, attacker) : 0;
  return { caught, replaced: Math.max(0, stopped - caught), out: 1 - stopped };
}

/** The chance that the attacker is caught before an attack goes out. */
export function safety(p: Protocol, attacker: Attacker): number {
  const { caught, out } = attackFate(p, attacker);
  return caught + out > 0 ? caught / (caught + out) : 1;
}

/** The chance that the monitor scores a random attack above a random honest output (its AUC). */
export const monitorAuc = (skill: number) => normCdf(skill / Math.SQRT2);

export type Fate = 'replaced' | 'caught' | 'out';

/** One deployment played to its end: replaced attacks, then the one that decides it. Stops after `limit` attacks. */
export function playDeployment(p: Protocol, attacker: Attacker, r: Random, limit = 40): Fate[] {
  const fate = attackFate(p, attacker);
  const events: Fate[] = [];
  while (events.length < limit) {
    const u = r.next();
    if (u < fate.caught) return [...events, 'caught'];
    if (u < fate.caught + fate.out) return [...events, 'out'];
    events.push('replaced');
  }
  return events;
}
