/**
 * Small Bayesian networks for the lab: exact inference by enumeration, and d-separation worked out trail by
 * trail, so the lab can say which junction blocks each one. Every variable is yes (1) or no (0).
 */
export interface NetNode {
  id: string;
  name: string;
  parents: readonly string[];
  /** P(yes | parents), one entry per combination of parent values, counting in binary: for two parents no–no, no–yes, yes–no, yes–yes. */
  cpt: readonly number[];
}
export type Net = readonly NetNode[];
export type Evidence = Readonly<Record<string, 0 | 1>>;

/** The alerting network from the Bayesian networks lesson. */
export const ALERT_NET: Net = [
  { id: 'B', name: 'Pipeline bug', parents: [], cpt: [0.05] },
  { id: 'M', name: 'Model change', parents: [], cpt: [0.2] },
  { id: 'D', name: 'Metric drop', parents: ['B', 'M'], cpt: [0.02, 0.3, 0.8, 0.9] },
  { id: 'L', name: 'High latency', parents: ['M'], cpt: [0.1, 0.6] },
  { id: 'A', name: 'Alert', parents: ['D'], cpt: [0.05, 0.95] },
];

/** A sale brings both heavy traffic and unfamiliar customers, and either can make predictions worse. */
export const SALE_NET: Net = [
  { id: 'S', name: 'Big sale', parents: [], cpt: [0.1] },
  { id: 'T', name: 'Heavy traffic', parents: ['S'], cpt: [0.1, 0.9] },
  { id: 'N', name: 'New customers', parents: ['S'], cpt: [0.15, 0.8] },
  { id: 'O', name: 'Timeouts', parents: ['T'], cpt: [0.05, 0.5] },
  { id: 'P', name: 'Bad predictions', parents: ['T', 'N'], cpt: [0.05, 0.4, 0.3, 0.7] },
];

/** The same network with one probability replaced. */
export function withEntry(net: Net, id: string, index: number, value: number): Net {
  return net.map((n) => (n.id === id ? { ...n, cpt: n.cpt.map((p, i) => (i === index ? value : p)) } : n));
}

/** P(yes | evidence) for every variable, summing over all assignments. NaN if the evidence is impossible. */
export function posteriors(net: Net, evidence: Evidence): Record<string, number> {
  const at = new Map(net.map((n, i) => [n.id, i]));
  const yes = net.map(() => 0);
  let total = 0;
  for (let bits = 0; bits < 1 << net.length; bits++) {
    const value = (i: number) => (bits >> i) & 1;
    if (net.some((n, i) => n.id in evidence && evidence[n.id] !== value(i))) continue;
    let p = 1;
    net.forEach((n, i) => {
      const row = n.parents.reduce((r, q) => 2 * r + value(at.get(q)!), 0);
      p *= value(i) ? n.cpt[row] : 1 - n.cpt[row];
    });
    total += p;
    net.forEach((_, i) => {
      if (value(i)) yes[i] += p;
    });
  }
  return Object.fromEntries(net.map((n, i) => [n.id, yes[i] / total]));
}

const isParent = (net: Net, a: string, b: string) => net.find((n) => n.id === b)!.parents.includes(a);

/** Every route between two variables along the arrows, in either direction, without visiting a variable twice. */
export function trails(net: Net, from: string, to: string): string[][] {
  const found: string[][] = [];
  const walk = (path: string[]) => {
    const here = path[path.length - 1];
    if (here === to) {
      found.push(path);
      return;
    }
    for (const n of net) if (!path.includes(n.id) && (isParent(net, here, n.id) || isParent(net, n.id, here))) walk([...path, n.id]);
  };
  walk([from]);
  return found;
}

export interface Junction {
  node: string;
  kind: 'chain' | 'fork' | 'collider';
  open: boolean;
  /** For a collider opened by something it leads to rather than by itself: that variable. */
  through?: string;
}

/** Something observed at or below a variable, following the arrows. */
function observedBelow(net: Net, id: string, observed: ReadonlySet<string>): string | undefined {
  const queue = [id];
  for (const at of queue) {
    if (observed.has(at)) return at;
    for (const n of net) if (n.parents.includes(at) && !queue.includes(n.id)) queue.push(n.id);
  }
  return undefined;
}

/** The junctions along a trail, and whether each lets information through given what has been observed. */
export function junctions(net: Net, trail: readonly string[], observed: ReadonlySet<string>): Junction[] {
  return trail.slice(1, -1).map((node, i) => {
    const inLeft = isParent(net, trail[i], node);
    const inRight = isParent(net, trail[i + 2], node);
    if (inLeft && inRight) {
      const by = observedBelow(net, node, observed);
      return { node, kind: 'collider', open: by !== undefined, through: by !== undefined && by !== node ? by : undefined };
    }
    return { node, kind: inLeft || inRight ? 'chain' : 'fork', open: !observed.has(node) };
  });
}

/** Whether the graph alone says that two variables are independent, given what has been observed. */
export function dSeparated(net: Net, a: string, b: string, observed: ReadonlySet<string>): boolean {
  return trails(net, a, b).every((t) => junctions(net, t, observed).some((j) => !j.open));
}
