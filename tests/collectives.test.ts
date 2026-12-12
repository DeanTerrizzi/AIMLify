import { describe, expect, it } from 'vitest';
import {
  LINKS,
  busBandwidth,
  crossoverBytes,
  formatBytes,
  formatSeconds,
  naiveTime,
  popcount,
  ringBytesPerGpu,
  ringLatencyShare,
  ringStates,
  ringTime,
  treeTime,
} from '@/lib/ml/collectives';

describe('ring all-reduce', () => {
  it('ends with every GPU holding every chunk summed over all GPUs', () => {
    for (const n of [2, 3, 4, 5, 8]) {
      const states = ringStates(n);
      expect(states).toHaveLength(1 + 2 * (n - 1));
      const full = (1 << n) - 1;
      expect(states.at(-1)!.contrib.every((row) => row.every((m) => m === full))).toBe(true);
    }
  });

  it('finishes reduce-scatter with GPU i owning the complete chunk i + 1', () => {
    const n = 5;
    const states = ringStates(n);
    const afterScatter = states[n - 1].contrib;
    const full = (1 << n) - 1;
    for (let i = 0; i < n; i++) {
      expect(afterScatter[i][(i + 1) % n]).toBe(full);
      expect(afterScatter[i].filter((m) => m === full)).toHaveLength(1);
    }
  });

  it('has every GPU send exactly one chunk per step, to its neighbour', () => {
    const n = 6;
    for (const state of ringStates(n).slice(1)) {
      expect(state.transfers.map((t) => t.from).sort()).toEqual([0, 1, 2, 3, 4, 5]);
      expect(state.transfers.every((t) => t.to === (t.from + 1) % n)).toBe(true);
      expect(new Set(state.transfers.map((t) => t.chunk)).size).toBe(n);
    }
  });

  it('counts contributions', () => {
    expect(popcount(0b1011)).toBe(3);
    expect(popcount(0)).toBe(0);
  });
});

describe('alpha–beta costs', () => {
  const ib = LINKS.infiniband;

  it('sends 2(n − 1)/n of the message per GPU, nearly independent of n', () => {
    expect(ringBytesPerGpu(4, 1e9)).toBeCloseTo(1.5e9, 0);
    expect(ringBytesPerGpu(1024, 1e9) / 1e9).toBeCloseTo(2, 2);
  });

  it('matches the formulas', () => {
    expect(ringTime(8, 1e8, ib)).toBeCloseTo(14 * 6e-6 + (14 / 8) * (1e8 / 50e9), 12);
    expect(treeTime(8, 1e8, ib)).toBeCloseTo(6 * 6e-6 + 2e8 / 50e9, 12);
    expect(naiveTime(8, 1e8, ib)).toBeCloseTo(14 * (6e-6 + 1e8 / 50e9), 12);
    for (const bytes of [1e3, 1e6, 1e9]) expect(naiveTime(1024, bytes, ib)).toBeGreaterThan(ringTime(1024, bytes, ib));
    expect(ringTime(1, 1e8, ib)).toBe(0);
  });

  it('puts the ring–tree crossover where the two times are equal', () => {
    const n = 64;
    const s = crossoverBytes(n, ib)!;
    expect(ringTime(n, s, ib)).toBeCloseTo(treeTime(n, s, ib), 12);
    expect(ringTime(n, s * 2, ib)).toBeLessThan(treeTime(n, s * 2, ib));
    expect(ringTime(n, s / 2, ib)).toBeGreaterThan(treeTime(n, s / 2, ib));
    expect(crossoverBytes(3, ib)).toBeNull();
  });

  it('is latency-bound for small messages and bandwidth-bound for large ones', () => {
    expect(ringLatencyShare(64, 1e3, ib)).toBeGreaterThan(0.99);
    expect(ringLatencyShare(64, 1e9, ib)).toBeLessThan(0.05);
  });

  it('reports bus bandwidth close to the link speed for large messages', () => {
    const n = 16;
    const bytes = 4e9;
    expect(busBandwidth(n, bytes, ringTime(n, bytes, ib)) / ib.beta).toBeGreaterThan(0.99);
  });

  it('formats sizes and times', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(25e6)).toBe('25 MB');
    expect(formatBytes(1.5e9)).toBe('1.5 GB');
    expect(formatSeconds(4.2e-6)).toBe('4.2 µs');
    expect(formatSeconds(0.0123)).toBe('12 ms');
    expect(formatSeconds(2.5)).toBe('2.50 s');
  });
});
