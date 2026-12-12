import { describe, expect, it } from 'vitest';
import { OUTAGE, SPAN, eventTimeWindows, generateStream, processingTimeWindows } from '@/lib/ml/streams';

const stream = (over: Partial<Parameters<typeof generateStream>[0]> = {}) => generateStream({ meanDelay: 1.5, offline: 0.02, outage: false, seed: 1, ...over });

describe('event streams', () => {
  it('delivers events in arrival order, never before they happen', () => {
    for (const outage of [false, true]) {
      const events = stream({ outage });
      expect(events.length).toBeGreaterThan(500);
      events.forEach((e, i) => {
        expect(e.arrive).toBeGreaterThanOrEqual(e.t);
        if (i) expect(e.arrive).toBeGreaterThanOrEqual(events[i - 1].arrive);
      });
    }
  });

  it('delivers nothing during an outage', () => {
    const events = stream({ outage: true });
    expect(events.some((e) => e.arrive >= OUTAGE[0] && e.arrive < OUTAGE[1])).toBe(false);
  });
});

describe('event-time windows', () => {
  it('counts every event once, either in the first result or as late', () => {
    const run = eventTimeWindows(stream(), 10, 3);
    const truth = run.windows.reduce((a, w) => a + w.truth, 0);
    const first = run.windows.reduce((a, w) => a + w.first, 0);
    expect(truth).toBe(run.total);
    expect(first + run.lateCount).toBe(run.total);
  });

  it('trades completeness for delay as the watermark lag grows', () => {
    const events = stream();
    const runs = [0, 2, 5, 10, 20].map((lag) => eventTimeWindows(events, 10, lag));
    for (let i = 1; i < runs.length; i++) {
      expect(runs[i].lateCount).toBeLessThanOrEqual(runs[i - 1].lateCount);
      expect(runs[i].medianDelay).toBeGreaterThan(runs[i - 1].medianDelay);
    }
    expect(runs[0].lateShare).toBeGreaterThan(0.1);
    // Results wait for about the lag, plus the time it takes a newer event to arrive.
    runs.forEach((run, i) => {
      const lag = [0, 2, 5, 10, 20][i];
      expect(run.medianDelay).toBeGreaterThanOrEqual(lag);
      expect(run.medianDelay).toBeLessThan(lag + 2);
    });
  });

  it('is never late with a generous lag and no offline devices, but offline devices are hard to wait for', () => {
    expect(eventTimeWindows(stream({ offline: 0 }), 10, 20).lateCount).toBe(0);
    const offline = eventTimeWindows(stream({ offline: 0.1 }), 10, 20);
    expect(offline.lateShare).toBeGreaterThan(0.03);
  });

  it('delays results during an outage instead of getting them wrong', () => {
    const run = eventTimeWindows(stream({ outage: true }), 10, 3);
    const hit = run.windows.find((w) => w.start === OUTAGE[0])!;
    expect(hit.emitAt).toBeGreaterThan(OUTAGE[1]);
    expect(hit.first).toBeGreaterThan(0.9 * hit.truth);
  });
});

describe('processing-time windows', () => {
  it('misplaces more events as the network gets slower', () => {
    const fast = processingTimeWindows(stream({ meanDelay: 0.5 }), 10);
    const slow = processingTimeWindows(stream({ meanDelay: 5 }), 10);
    expect(fast.wrongShare).toBeLessThan(slow.wrongShare);
    expect(slow.wrongShare).toBeGreaterThan(0.3);
  });

  it('turns an outage into a hole and then a spike', () => {
    const run = processingTimeWindows(stream({ outage: true }), 10);
    const k = OUTAGE[0] / 10;
    expect(run.counts[k]).toBe(0);
    expect(run.counts[k + 1]).toBeGreaterThan(1.5 * run.truth[k + 1]);
    expect(run.worstError).toBeGreaterThanOrEqual(0.99);
    expect(run.counts.length).toBe(SPAN / 10);
  });
});
