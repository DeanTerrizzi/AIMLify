import { describe, expect, it } from 'vitest';
import { ALERT_NET, SALE_NET, dSeparated, junctions, posteriors, trails, withEntry, type Evidence, type Net } from '@/lib/ml/bayesnet';

const subsets = <T,>(xs: readonly T[]): T[][] => xs.reduce<T[][]>((acc, x) => [...acc, ...acc.map((s) => [...s, x])], [[]]);

/** The lesson's test: keep the ancestors, connect parents that share a child, drop the arrows, remove what's observed. */
function moralised(net: Net, a: string, b: string, given: readonly string[]): boolean {
  const parents = (id: string) => net.find((n) => n.id === id)!.parents;
  const keep = new Set([a, b, ...given]);
  for (const id of keep) for (const p of parents(id)) keep.add(p);
  const links = new Map([...keep].map((id) => [id, new Set<string>()]));
  const link = (x: string, y: string) => {
    links.get(x)!.add(y);
    links.get(y)!.add(x);
  };
  for (const id of keep) {
    const ps = parents(id);
    ps.forEach((p, i) => {
      link(p, id);
      ps.slice(i + 1).forEach((q) => link(p, q));
    });
  }
  const seen = new Set([a]);
  for (const at of seen) for (const next of links.get(at)!) if (!given.includes(next)) seen.add(next);
  return !seen.has(b);
}

function everyCase(net: Net, check: (a: string, b: string, given: string[]) => void) {
  const ids = net.map((n) => n.id);
  for (const a of ids) for (const b of ids) if (a < b) for (const given of subsets(ids.filter((v) => v !== a && v !== b))) check(a, b, given);
}

describe('Bayesian network lab', () => {
  it('matches the lesson on the alerting network', () => {
    const bug = (e: Evidence) => posteriors(ALERT_NET, e).B;
    expect(bug({})).toBeCloseTo(0.05, 12);
    expect(bug({ M: 1 })).toBeCloseTo(0.05, 12);
    expect(bug({ A: 1 })).toBeCloseTo(0.259, 3);
    expect(bug({ A: 1, M: 1 })).toBeCloseTo(0.124, 3);
    expect(bug({ A: 1, M: 0 })).toBeCloseTo(0.373, 3);
    // P(D) = Σ P(b) P(m) P(D | b, m), by hand.
    expect(posteriors(ALERT_NET, {}).D).toBeCloseTo(0.95 * 0.8 * 0.02 + 0.95 * 0.2 * 0.3 + 0.05 * 0.8 * 0.8 + 0.05 * 0.2 * 0.9, 12);
  });

  it('gives known variables a probability of 0 or 1, and changes one table entry at a time', () => {
    expect(posteriors(SALE_NET, { T: 1, N: 0 })).toMatchObject({ T: 1, N: 0 });
    const common = withEntry(ALERT_NET, 'B', 0, 0.5);
    expect(posteriors(common, {}).B).toBeCloseTo(0.5, 12);
    expect(ALERT_NET[0].cpt[0]).toBe(0.05);
  });

  it('agrees with the moralised-graph test for every pair and every set of observations', () => {
    for (const net of [ALERT_NET, SALE_NET]) everyCase(net, (a, b, given) => expect(dSeparated(net, a, b, new Set(given)), `${a} ${b} | ${given}`).toBe(moralised(net, a, b, given)));
  });

  it('agrees with the probabilities: blocked means no effect, open means some effect', () => {
    for (const net of [ALERT_NET, SALE_NET])
      everyCase(net, (a, b, given) => {
        let largest = 0;
        for (let bits = 0; bits < 1 << given.length; bits++) {
          const e = Object.fromEntries(given.map((g, i) => [g, ((bits >> i) & 1) as 0 | 1]));
          largest = Math.max(largest, Math.abs(posteriors(net, { ...e, [b]: 1 })[a] - posteriors(net, { ...e, [b]: 0 })[a]));
        }
        if (dSeparated(net, a, b, new Set(given))) expect(largest).toBeLessThan(1e-12);
        else expect(largest).toBeGreaterThan(1e-4);
      });
  });

  it('explains what blocks or opens each route', () => {
    expect(trails(SALE_NET, 'T', 'N')).toEqual([
      ['T', 'S', 'N'],
      ['T', 'P', 'N'],
    ]);
    const route = ['B', 'D', 'M'];
    expect(junctions(ALERT_NET, route, new Set())).toEqual([{ node: 'D', kind: 'collider', open: false, through: undefined }]);
    expect(junctions(ALERT_NET, route, new Set(['A']))).toEqual([{ node: 'D', kind: 'collider', open: true, through: 'A' }]);
    expect(junctions(ALERT_NET, route, new Set(['D', 'A']))[0]).toMatchObject({ open: true, through: undefined });
    expect(junctions(ALERT_NET, ['A', 'D', 'M', 'L'], new Set(['M'])).map((j) => [j.kind, j.open])).toEqual([
      ['chain', true],
      ['fork', false],
    ]);
  });
});
