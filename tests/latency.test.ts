import { describe, expect, it } from 'vitest';
import { SLOW_MS, anySlow, percentileSorted, shareAbove, simulateFanout, slowCallProb } from '@/lib/ml/latency';

describe('tail latency model', () => {
  it('computes percentiles like NumPy', () => {
    const xs = Float64Array.from([1, 2, 3, 4, 5]);
    expect(percentileSorted(xs, 50)).toBe(3);
    expect(percentileSorted(xs, 25)).toBe(2);
    expect(percentileSorted(xs, 90)).toBeCloseTo(4.6, 12);
    expect(shareAbove(xs, 3)).toBeCloseTo(0.4, 12);
  });

  it('makes a 1% hiccup the median experience at a fan-out of 100', () => {
    expect(anySlow(0.01, 100)).toBeCloseTo(0.634, 3);
    const one = simulateFanout(4000, 1, 0.01, null, 3);
    const hundred = simulateFanout(3000, 100, 0.01, null, 3);
    // One call: typical 10 ms, and about 1% over the target.
    expect(percentileSorted(one.calls, 50)).toBeGreaterThan(8);
    expect(percentileSorted(one.calls, 50)).toBeLessThan(12);
    expect(one.callSlow).toBeGreaterThan(0.008);
    expect(one.callSlow).toBeLessThan(0.012);
    // A hundred calls: close to 1 - 0.99^100 of requests are slow.
    expect(Math.abs(shareAbove(hundred.requests, SLOW_MS) - anySlow(hundred.callSlow, 100))).toBeLessThan(0.03);
    expect(percentileSorted(hundred.requests, 50)).toBeGreaterThan(SLOW_MS);
  });

  it('cuts the tail with hedged requests at a small cost in extra load', () => {
    const plain = simulateFanout(3000, 100, 0.01, null, 5);
    const hedged = simulateFanout(3000, 100, 0.01, 20, 5);
    expect(shareAbove(plain.requests, SLOW_MS)).toBeGreaterThan(0.55);
    expect(shareAbove(hedged.requests, SLOW_MS)).toBeLessThan(0.05);
    expect(hedged.backupShare).toBeGreaterThan(0.01);
    expect(hedged.backupShare).toBeLessThan(0.06);
    expect(plain.backupShare).toBe(0);
    // Hedging after the target itself can't rescue calls from missing it.
    const late = simulateFanout(500, 1, 0.01, 60, 5);
    expect(late.callSlow).toBeCloseTo(late.callSlowUnhedged, 12);
  });

  it('computes the slow-call probability exactly, matching the simulation', () => {
    const big = simulateFanout(10, 1, 0.02, null, 9, 400000);
    expect(Math.abs(slowCallProb(SLOW_MS, 0.02, null) - big.callSlowUnhedged)).toBeLessThan(0.0008);
    expect(Math.abs(slowCallProb(25, 0.02, null) - shareAbove(big.calls, 25))).toBeLessThan(0.002);
    const hedged = simulateFanout(10, 1, 0.05, 20, 9, 400000);
    expect(Math.abs(slowCallProb(SLOW_MS, 0.05, 20) - hedged.callSlow)).toBeLessThan(0.0004);
    // No hiccups: only the log-normal body, which almost never reaches 50 ms.
    expect(slowCallProb(SLOW_MS, 0, null)).toBeLessThan(1e-5);
    // Hedging after the target changes nothing.
    expect(slowCallProb(SLOW_MS, 0.01, 60)).toBe(slowCallProb(SLOW_MS, 0.01, null));
  });
});
