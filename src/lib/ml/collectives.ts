/*
 * Collective communication for the all-reduce lab: a step-by-step ring all-reduce, and alpha–beta cost models
 * (a fixed latency per message plus bytes over bandwidth) for three ways of doing the same all-reduce.
 */

export interface Link {
  label: string;
  /** Latency per message, in seconds. */
  alpha: number;
  /** Bandwidth per GPU in one direction, in bytes per second. */
  beta: number;
}

/** Rough figures per GPU: NVLink inside an 8-GPU node, InfiniBand NDR and 100 Gb/s Ethernet between nodes. */
export const LINKS = {
  nvlink: { label: 'NVLink', alpha: 3e-6, beta: 450e9 },
  infiniband: { label: 'InfiniBand', alpha: 6e-6, beta: 50e9 },
  ethernet: { label: 'Ethernet', alpha: 25e-6, beta: 12.5e9 },
} satisfies Record<string, Link>;

export type LinkId = keyof typeof LINKS;

/** Ring: reduce-scatter then all-gather, 2(n − 1) steps that each move 1/n of the data. */
export function ringTime(n: number, bytes: number, link: Link): number {
  if (n < 2) return 0;
  return 2 * (n - 1) * link.alpha + ((2 * (n - 1)) / n) * (bytes / link.beta);
}

/** Pipelined double binary tree: a reduce up and a broadcast down, each about log₂ n hops deep. */
export function treeTime(n: number, bytes: number, link: Link): number {
  if (n < 2) return 0;
  return 2 * Math.ceil(Math.log2(n)) * link.alpha + (2 * bytes) / link.beta;
}

/**
 * One GPU receives everyone's data, adds it up and sends the result back. Its own link carries every message,
 * one after another, so both the latency and the bytes grow with n.
 */
export function naiveTime(n: number, bytes: number, link: Link): number {
  if (n < 2) return 0;
  return 2 * (n - 1) * (link.alpha + bytes / link.beta);
}

/** Bytes each GPU sends in a ring all-reduce. */
export function ringBytesPerGpu(n: number, bytes: number): number {
  return n < 2 ? 0 : ((2 * (n - 1)) / n) * bytes;
}

/** The share of the ring's time spent on per-message latency rather than on moving bytes. */
export function ringLatencyShare(n: number, bytes: number, link: Link): number {
  const t = ringTime(n, bytes, link);
  return t === 0 ? 0 : (2 * (n - 1) * link.alpha) / t;
}

/** The message size above which the ring beats the tree, or null when the ring is never slower. */
export function crossoverBytes(n: number, link: Link): number | null {
  const extraHops = n - 1 - Math.ceil(Math.log2(n));
  if (n < 2 || extraHops <= 0) return null;
  return n * link.beta * link.alpha * extraHops;
}

/** NCCL's "bus bandwidth": the algorithm bandwidth scaled so that it is comparable with the link's speed. */
export function busBandwidth(n: number, bytes: number, seconds: number): number {
  return seconds > 0 ? (bytes / seconds) * ((2 * (n - 1)) / n) : 0;
}

export interface Transfer {
  from: number;
  to: number;
  chunk: number;
}

export interface RingState {
  phase: 'start' | 'reduce-scatter' | 'all-gather';
  /** Step number within its phase, from 1 (0 for the start). */
  step: number;
  /** contrib[gpu][chunk] is a bit mask of the GPUs whose data has been added into that chunk on that GPU. */
  contrib: number[][];
  /** The transfers made in this step. */
  transfers: Transfer[];
}

/** Every state of a ring all-reduce on n GPUs, each buffer split into n chunks: 1 + 2(n − 1) states. */
export function ringStates(n: number): RingState[] {
  let contrib = Array.from({ length: n }, (_, g) => Array.from({ length: n }, () => 1 << g));
  const states: RingState[] = [{ phase: 'start', step: 0, contrib, transfers: [] }];
  for (let t = 0; t < n - 1; t++) {
    const next = contrib.map((row) => [...row]);
    const transfers: Transfer[] = [];
    for (let i = 0; i < n; i++) {
      const chunk = (((i - t) % n) + n) % n;
      const to = (i + 1) % n;
      next[to][chunk] |= contrib[i][chunk];
      transfers.push({ from: i, to, chunk });
    }
    contrib = next;
    states.push({ phase: 'reduce-scatter', step: t + 1, contrib, transfers });
  }
  for (let t = 0; t < n - 1; t++) {
    const next = contrib.map((row) => [...row]);
    const transfers: Transfer[] = [];
    for (let i = 0; i < n; i++) {
      const chunk = (((i + 1 - t) % n) + n) % n;
      const to = (i + 1) % n;
      next[to][chunk] = contrib[i][chunk];
      transfers.push({ from: i, to, chunk });
    }
    contrib = next;
    states.push({ phase: 'all-gather', step: t + 1, contrib, transfers });
  }
  return states;
}

export function popcount(mask: number): number {
  let count = 0;
  for (let m = mask; m; m &= m - 1) count++;
  return count;
}

export function formatBytes(bytes: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let u = 0;
  while (value >= 1000 && u < units.length - 1) {
    value /= 1000;
    u++;
  }
  return `${value >= 100 || u === 0 ? Math.round(value) : value.toFixed(value >= 10 ? 0 : 1)} ${units[u]}`;
}

export function formatSeconds(seconds: number): string {
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(seconds < 1e-5 ? 1 : 0)} µs`;
  if (seconds < 1) return `${(seconds * 1e3).toFixed(seconds < 1e-2 ? 1 : 0)} ms`;
  return `${seconds.toFixed(seconds < 10 ? 2 : 1)} s`;
}
