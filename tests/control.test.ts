import { describe, expect, it } from 'vitest';
import { ANY_TIME, attackAbove, attackFate, auditLine, monitorAuc, playDeployment, safety, type Protocol } from '@/lib/ml/control';
import { Random } from '@/lib/random';
import { normCdf } from '@/lib/stats';

const protocol = (over: Partial<Protocol> = {}): Protocol => ({ skill: 2, audit: 0.02, defer: 0, ...over });

describe('trusted monitoring', () => {
  it('matches the lesson: 48%, 70% and 88% as more outputs are replaced', () => {
    expect(safety(protocol(), ANY_TIME)).toBeCloseTo(0.478, 2);
    expect(safety(protocol({ defer: 0.1 }), ANY_TIME)).toBeCloseTo(0.7, 2);
    expect(safety(protocol({ defer: 0.3 }), ANY_TIME)).toBeCloseTo(0.884, 2);
  });

  it('never catches anyone without audits, and a blind monitor audits attacks no more often than honest work', () => {
    expect(safety(protocol({ audit: 0, defer: 0.6 }), ANY_TIME)).toBe(0);
    expect(attackFate(protocol({ skill: 0, audit: 0.05 }), ANY_TIME).caught).toBeCloseTo(0.05, 6);
    expect(monitorAuc(0)).toBeCloseTo(0.5, 6);
    const f = attackFate(protocol({ defer: 0.2 }), { chances: 10, foresight: 0.4 });
    expect(f.caught + f.replaced + f.out).toBeCloseTo(1, 10);
  });

  it('agrees with drawing the attacks one by one', () => {
    const r = new Random(5);
    const attacker = { chances: 10, foresight: 0.5 };
    const line = auditLine(protocol({ audit: 0.1 }));
    const trials = 40000;
    let above = 0;
    for (let i = 0; i < trials; i++) {
      let guess = Infinity;
      for (let k = 0; k < attacker.chances; k++) guess = Math.min(guess, r.normal());
      if (2 + 0.5 * guess + Math.sqrt(0.75) * r.normal() > line) above++;
    }
    expect(Math.abs(above / trials - attackAbove(line, 2, attacker))).toBeLessThan(0.01);
  });

  it('gets worse the better the attacker predicts the monitor', () => {
    const levels = [0, 0.25, 0.5, 0.75, 1].map((foresight) => safety(protocol({ defer: 0.1 }), { chances: 10, foresight }));
    levels.slice(1).forEach((s, i) => expect(s).toBeLessThan(levels[i]));
    expect(levels[0]).toBeCloseTo(safety(protocol({ defer: 0.1 }), ANY_TIME), 10);
    // Knowing the score exactly means every one of the ten chances has to look suspicious.
    expect(attackAbove(1, 2, { chances: 10, foresight: 1 })).toBeCloseTo((1 - normCdf(-1)) ** 10, 10);
    expect(attackAbove(1, 2, { chances: 10, foresight: 0.999 })).toBeCloseTo((1 - normCdf(-1)) ** 10, 1);
  });

  it('plays deployments that end as often as the formula says', () => {
    const r = new Random(9);
    const p = protocol({ defer: 0.3 });
    const ends = Array.from({ length: 6000 }, () => playDeployment(p, ANY_TIME, r));
    const caught = ends.filter((e) => e[e.length - 1] === 'caught').length / ends.length;
    expect(Math.abs(caught - safety(p, ANY_TIME))).toBeLessThan(0.02);
    expect(ends.every((e) => e.slice(0, -1).every((f) => f === 'replaced'))).toBe(true);
  });
});
