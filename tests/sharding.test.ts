import { describe, expect, it } from 'vitest';
import { PARTITIONS, assign, buildRing, movedShare, nodeLoads, partitionOwners, ringLookup } from '@/lib/ml/sharding';

const K = 3000;
const imbalance = (loads: number[]) => Math.max(...loads) * loads.length;

describe('sharding strategies', () => {
  it('moves almost every key with hash mod N', () => {
    expect(movedShare(assign('mod', K, 10, 1), assign('mod', K, 11, 1))).toBeGreaterThan(0.85);
  });

  it('moves about 1/N of the keys with fixed partitions or a ring with virtual nodes, all to the new node', () => {
    for (const strategy of ['partitions', 'ring'] as const) {
      const before = assign(strategy, K, 10, 100);
      const after = assign(strategy, K, 11, 100);
      const moved = movedShare(before, after);
      expect(moved).toBeGreaterThan(0.05);
      expect(moved).toBeLessThan(0.14);
      for (let k = 0; k < K; k++) if (before[k] !== after[k]) expect(after[k]).toBe(10);
    }
  });

  it('hands out partitions evenly and keeps them stable', () => {
    const owners = partitionOwners(10);
    const counts = new Array(10).fill(0);
    for (const o of owners) counts[o]++;
    expect(counts.reduce((a, b) => a + b, 0)).toBe(PARTITIONS);
    expect(Math.max(...counts) - Math.min(...counts)).toBeLessThanOrEqual(1);
  });

  it('wraps around the ring', () => {
    const ring = buildRing(3, 4);
    expect(ringLookup(ring, 0xffffffff)).toBe(ring.owners[0]);
    expect(ringLookup(ring, ring.points[2])).toBe(ring.owners[2]);
  });

  it('balances load only with many virtual nodes', () => {
    expect(imbalance(nodeLoads('ring', K, 10, 1, 0, 1))).toBeGreaterThan(2);
    expect(imbalance(nodeLoads('ring', K, 10, 100, 0, 1))).toBeLessThan(1.35);
  });

  it('cannot spread a hot key by hashing, but salting can', () => {
    const hot = imbalance(nodeLoads('partitions', K, 10, 1, 0.3, 1));
    const salted = imbalance(nodeLoads('partitions', K, 10, 1, 0.3, 10));
    expect(hot).toBeGreaterThan(3.5);
    expect(salted).toBeLessThan(2.2);
    const total = nodeLoads('ring', K, 7, 50, 0.3, 5).reduce((a, b) => a + b, 0);
    expect(total).toBeCloseTo(1, 10);
  });
});
