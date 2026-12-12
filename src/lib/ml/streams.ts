import { Random } from '@/lib/random';

/*
 * Windowed counts over an event stream, for the stream-windows lab. Times are in seconds. Events happen at a
 * rate that rises and falls, and reach the stream processor after a network delay. A few come from devices
 * that were offline and arrive very late. An optional network outage holds everything back for a while, then
 * delivers the backlog in a rush.
 */

/** Seconds of event time shown. Every window size offered divides it. */
export const SPAN = 60;
/** Event time simulated after the span, so the watermark passes the end of every window shown. */
const TAIL = 60;
/** Mean events per second. */
const RATE = 6;
export const OUTAGE: readonly [number, number] = [20, 30];
/** Events per second delivered from the backlog once the outage ends. */
const DRAIN = 40;
export const OFFLINE_DELAY: readonly [number, number] = [8, 50];

export interface StreamEvent {
  /** When it happened (event time). */
  t: number;
  /** When the stream processor received it (processing time). */
  arrive: number;
}

export interface StreamParams {
  /** Mean network delay. */
  meanDelay: number;
  /** Share of events from devices that were offline, which arrive 8 to 50 s late. */
  offline: number;
  outage: boolean;
  seed: number;
}

/** Events in arrival order. The same seed gives the same events, whatever the delays. */
export function generateStream(p: StreamParams): StreamEvent[] {
  const rng = new Random(p.seed);
  const phase = rng.uniform(0, 2 * Math.PI);
  const events: StreamEvent[] = [];
  for (let sec = 0; sec < SPAN + TAIL; sec++) {
    const n = rng.poisson(RATE * (1 + 0.5 * Math.sin((2 * Math.PI * sec) / 40 + phase)));
    for (let i = 0; i < n; i++) {
      // Always draw the same four numbers per event, so changing a delay moves events but never swaps them.
      const t = sec + rng.uniform();
      const uDelay = rng.uniform();
      const uOffline = rng.uniform();
      const uLong = rng.uniform();
      let delay = 0.1 - p.meanDelay * Math.log(1 - uDelay);
      if (uOffline < p.offline) delay += OFFLINE_DELAY[0] + (OFFLINE_DELAY[1] - OFFLINE_DELAY[0]) * uLong;
      events.push({ t, arrive: t + delay });
    }
  }
  events.sort((a, b) => a.arrive - b.arrive);
  if (p.outage) {
    // Nothing arrives during the outage. Afterwards the backlog drains first-in, first-out, and anything that
    // arrives while it drains joins the back of the queue.
    let freeAt = OUTAGE[1];
    for (const e of events) {
      if (e.arrive < OUTAGE[0]) continue;
      if (e.arrive < freeAt) {
        e.arrive = freeAt;
        freeAt += 1 / DRAIN;
      }
    }
  }
  return events;
}

export interface WindowResult {
  start: number;
  end: number;
  /** Events that happened in the window. */
  truth: number;
  /** The count in the window's first result. */
  first: number;
  /** Processing time of the first result. */
  emitAt: number;
  /** Processing time of the last event to arrive for this window. */
  lastArrival: number;
}

export interface EventTimeRun {
  windows: WindowResult[];
  /** One flag per event, in arrival order: did it arrive after its window's first result? */
  late: Uint8Array;
  /** The watermark as a staircase of [watermark, processing time] points. */
  watermark: [number, number][];
  /** Share of the events in the span that arrived late. */
  lateShare: number;
  lateCount: number;
  total: number;
  /** Median over windows of the time from the window's end to its first result. */
  medianDelay: number;
}

function median(values: number[]): number {
  if (!values.length) return NaN;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Tumbling event-time windows. The watermark is the largest event time seen so far minus `lag`, and a window
 * emits its first result as soon as the watermark passes its end. Events for a window that has already
 * emitted are late.
 */
export function eventTimeWindows(events: StreamEvent[], size: number, lag: number): EventTimeRun {
  const count = Math.round(SPAN / size);
  const windows: WindowResult[] = Array.from({ length: count }, (_, k) => ({ start: k * size, end: (k + 1) * size, truth: 0, first: 0, emitAt: Infinity, lastArrival: 0 }));
  const late = new Uint8Array(events.length);
  const watermark: [number, number][] = [];
  let maxSeen = -Infinity;
  let nextToClose = 0;
  let lateCount = 0;
  let total = 0;
  events.forEach((e, i) => {
    const k = Math.floor(e.t / size);
    if (k < count) {
      const w = windows[k];
      total++;
      w.truth++;
      w.lastArrival = Math.max(w.lastArrival, e.arrive);
      if (Number.isFinite(w.emitAt)) {
        late[i] = 1;
        lateCount++;
      } else w.first++;
    }
    if (e.t > maxSeen) {
      const before = maxSeen - lag;
      maxSeen = e.t;
      const now = maxSeen - lag;
      if (Number.isFinite(before)) watermark.push([before, e.arrive]);
      watermark.push([now, e.arrive]);
      while (nextToClose < count && windows[nextToClose].end <= now) windows[nextToClose++].emitAt = e.arrive;
    }
  });
  return {
    windows,
    late,
    watermark,
    lateShare: total ? lateCount / total : 0,
    lateCount,
    total,
    medianDelay: median(windows.map((w) => w.emitAt - w.end)),
  };
}

export interface ProcessingTimeRun {
  /** Events counted in each window: those that arrived during it. */
  counts: number[];
  /** Events that happened during each window. */
  truth: number[];
  /** One flag per event, in arrival order: was it counted in a different window from the one it happened in? */
  wrong: Uint8Array;
  wrongShare: number;
  /** Total absolute error of the counts, as a share of all events. */
  countError: number;
  /** The largest error in any one window, relative to its true count. */
  worstError: number;
}

/** Tumbling processing-time windows: each event is counted in the window during which it arrived. */
export function processingTimeWindows(events: StreamEvent[], size: number): ProcessingTimeRun {
  const count = Math.round(SPAN / size);
  const counts = new Array<number>(count).fill(0);
  const truth = new Array<number>(count).fill(0);
  const wrong = new Uint8Array(events.length);
  let wrongCount = 0;
  let total = 0;
  events.forEach((e, i) => {
    const happened = Math.floor(e.t / size);
    const arrived = Math.floor(e.arrive / size);
    if (arrived < count) counts[arrived]++;
    if (happened < count) {
      truth[happened]++;
      total++;
      if (arrived !== happened) {
        wrong[i] = 1;
        wrongCount++;
      }
    }
  });
  const errors = counts.map((c, k) => Math.abs(c - truth[k]));
  return {
    counts,
    truth,
    wrong,
    wrongShare: total ? wrongCount / total : 0,
    countError: total ? errors.reduce((a, b) => a + b, 0) / total : 0,
    worstError: Math.max(0, ...errors.map((err, k) => (truth[k] ? err / truth[k] : 0))),
  };
}
