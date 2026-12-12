import { describe, expect, it } from 'vitest';
import { L0_TRIGGER, bloomFpr, btreeStats, contains, mergeRuns, readCost, simulateLsm, spaceAmplification } from '@/lib/ml/storage';
import { Random } from '@/lib/random';

const base = { writes: 60000, memtable: 250, ratio: 4, seed: 3 };

describe('LSM-tree simulator', () => {
  it('merges sorted runs into one sorted run without duplicates', () => {
    const merged = mergeRuns([Int32Array.from([1, 4, 9]), Int32Array.from([2, 4, 10]), Int32Array.from([0, 9])]);
    expect(Array.from(merged)).toEqual([0, 1, 2, 4, 9, 10]);
    expect(contains(merged, 4)).toBe(true);
    expect(contains(merged, 5)).toBe(false);
  });

  it('keeps every key it was given', () => {
    for (const policy of ['leveled', 'tiered'] as const) {
      const state = simulateLsm({ ...base, keySpace: 5000, policy });
      const rng = new Random(base.seed);
      const written = new Set<number>();
      for (let i = 0; i < base.writes; i++) written.add(Math.floor(rng.next() * 5000));
      expect(state.liveKeys).toBe(written.size);
    }
  });

  it('keeps one run per level under leveled compaction, and fewer than T runs per tier under tiering', () => {
    const leveled = simulateLsm({ ...base, keySpace: 2 ** 30, policy: 'leveled' });
    expect(leveled.levels[0].length).toBeLessThan(L0_TRIGGER);
    for (const level of leveled.levels.slice(1)) expect(level.length).toBeLessThanOrEqual(1);
    const tiered = simulateLsm({ ...base, keySpace: 2 ** 30, policy: 'tiered' });
    for (const level of tiered.levels) expect(level.length).toBeLessThan(base.ratio);
  });

  it('trades write amplification for read and space amplification', () => {
    const leveled = simulateLsm({ ...base, keySpace: 10000, policy: 'leveled' });
    const tiered = simulateLsm({ ...base, keySpace: 10000, policy: 'tiered' });
    expect(tiered.diskWrites).toBeLessThan(0.8 * leveled.diskWrites);
    expect(readCost(tiered, 0).runs).toBeGreaterThan(readCost(leveled, 0).runs);
    expect(spaceAmplification(tiered)).toBeGreaterThan(spaceAmplification(leveled) + 0.5);
    // Every write is logged and flushed at least once.
    expect(leveled.diskWrites).toBeGreaterThan(2 * base.writes * 0.99);
  });

  it('makes Bloom filters cut wasted reads', () => {
    expect(bloomFpr(0)).toBe(1);
    expect(bloomFpr(10)).toBeGreaterThan(0.005);
    expect(bloomFpr(10)).toBeLessThan(0.012);
    const state = simulateLsm({ ...base, keySpace: 10000, policy: 'tiered' });
    const without = readCost(state, 0);
    const withBloom = readCost(state, 10);
    expect(without.miss).toBe(without.runs);
    expect(withBloom.miss).toBeCloseTo(without.runs * bloomFpr(10), 12);
    expect(without.hit).toBeGreaterThan(2);
    expect(withBloom.hit).toBeLessThan(1.1);
  });

  it('models a B-tree that rewrites a page per update', () => {
    expect(btreeStats(100000, 128).writeAmp).toBe(33);
    expect(btreeStats(100000, 1024).writeAmp).toBe(5);
    expect(btreeStats(100000, 128).height).toBeGreaterThanOrEqual(2);
  });
});
