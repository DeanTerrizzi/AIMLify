import { Random } from '@/lib/random';

/*
 * A small LSM-tree simulator for the storage-engines lab, with a simple B-tree model to compare against.
 *
 * Keys are integers and every write is an upsert. Writes go to a write-ahead log and an in-memory memtable;
 * a full memtable is flushed to disk as a sorted run (an SSTable), and compaction merges runs so that reads
 * have fewer places to look. Records are counted, not bytes, so the amplification factors don't depend on
 * the record size. To keep the simulator small, compaction merges whole levels at once. Real engines merge
 * one file at a time, which spreads the work out but writes about as much in total.
 */

export type Compaction = 'leveled' | 'tiered';

export interface LsmParams {
  /** Distinct keys that writes are drawn from. */
  keySpace: number;
  /** Upserts to perform. */
  writes: number;
  /** Records per memtable flush. */
  memtable: number;
  /** Size ratio between neighbouring levels (leveled), or runs per tier (tiered). */
  ratio: number;
  policy: Compaction;
  seed: number;
}

/** Runs of L0 that trigger a compaction into L1 under leveled compaction. */
export const L0_TRIGGER = 4;

export interface LsmState {
  /** Records currently in the memtable. */
  memtable: number;
  /** levels[i] lists the sorted runs of level i, newest first. Each run is a sorted array of unique keys. */
  levels: Int32Array[][];
  /** Records written to disk so far: the write-ahead log, flushes and compactions. */
  diskWrites: number;
  /** Records written by compaction alone. */
  compactionWrites: number;
  /** (user writes, disk writes) after every flush. */
  history: [number, number][];
  /** Distinct keys stored (the live data). */
  liveKeys: number;
  /** A uniform sample of up to 2,000 live keys, for estimating lookup costs. */
  sample: Int32Array;
  flushes: number;
  compactions: number;
}

/** Union of sorted arrays of unique keys. */
export function mergeRuns(runs: Int32Array[]): Int32Array {
  if (runs.length === 1) return runs[0];
  let total = 0;
  for (const r of runs) total += r.length;
  const all = new Int32Array(total);
  let o = 0;
  for (const r of runs) {
    all.set(r, o);
    o += r.length;
  }
  all.sort();
  let n = 0;
  for (let i = 0; i < all.length; i++) if (i === 0 || all[i] !== all[i - 1]) all[n++] = all[i];
  return all.slice(0, n);
}

export function contains(run: Int32Array, key: number): boolean {
  let lo = 0;
  let hi = run.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (run[mid] === key) return true;
    if (run[mid] < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

/** Capacity (in records) of level i ≥ 1 under leveled compaction. */
export function levelCapacity(level: number, memtable: number, ratio: number): number {
  return L0_TRIGGER * memtable * Math.pow(ratio, level - 1);
}

export function simulateLsm(p: LsmParams): LsmState {
  const rng = new Random(p.seed);
  const levels: Int32Array[][] = [[]];
  const mem = new Set<number>();
  let diskWrites = 0;
  let compactionWrites = 0;
  let flushes = 0;
  let compactions = 0;
  const history: [number, number][] = [[0, 0]];

  const ensure = (i: number) => {
    while (levels.length <= i) levels.push([]);
  };
  const write = (run: Int32Array) => {
    diskWrites += run.length;
    compactionWrites += run.length;
    compactions++;
  };

  const compact = () => {
    if (p.policy === 'leveled') {
      if (levels[0].length >= L0_TRIGGER) {
        ensure(1);
        const out = mergeRuns([...levels[0], ...levels[1]]);
        write(out);
        levels[0] = [];
        levels[1] = [out];
      }
      for (let i = 1; i < levels.length; i++) {
        const run = levels[i][0];
        if (run && run.length > levelCapacity(i, p.memtable, p.ratio)) {
          ensure(i + 1);
          const out = mergeRuns([run, ...levels[i + 1]]);
          write(out);
          levels[i] = [];
          levels[i + 1] = [out];
        }
      }
    } else {
      for (let i = 0; i < levels.length; i++) {
        if (levels[i].length >= p.ratio) {
          ensure(i + 1);
          const out = mergeRuns(levels[i]);
          write(out);
          levels[i] = [];
          levels[i + 1].unshift(out);
        }
      }
    }
  };

  for (let w = 1; w <= p.writes; w++) {
    mem.add(Math.floor(rng.next() * p.keySpace));
    diskWrites++; // the write-ahead log
    if (mem.size >= p.memtable) {
      const run = Int32Array.from(mem).sort();
      mem.clear();
      diskWrites += run.length;
      flushes++;
      levels[0].unshift(run);
      compact();
      history.push([w, diskWrites]);
    }
  }
  if (history[history.length - 1][0] !== p.writes) history.push([p.writes, diskWrites]);

  const live = new Set<number>(mem);
  for (const level of levels) for (const run of level) for (const k of run) live.add(k);
  while (levels.length > 1 && levels[levels.length - 1].length === 0) levels.pop();
  const all = Int32Array.from(live);
  const sample = new Int32Array(Math.min(2000, all.length));
  const pick = new Random(p.seed + 104729);
  for (let i = 0; i < sample.length; i++) sample[i] = all[Math.floor(pick.next() * all.length)];
  return { memtable: mem.size, levels, diskWrites, compactionWrites, history, liveKeys: live.size, sample, flushes, compactions };
}

/** False-positive rate of a Bloom filter with `bitsPerKey` bits per key and the best number of hash functions. */
export function bloomFpr(bitsPerKey: number): number {
  if (bitsPerKey <= 0) return 1;
  const k = Math.max(1, Math.round(bitsPerKey * Math.LN2));
  return Math.pow(1 - Math.exp(-k / bitsPerKey), k);
}

export interface ReadCost {
  /** Expected disk reads for a lookup of a key that exists. */
  hit: number;
  /** Expected disk reads for a lookup of a key that doesn't exist. */
  miss: number;
  /** Sorted runs on disk. */
  runs: number;
}

/**
 * Expected disk reads per point lookup. Each run keeps its index in memory, so checking a run costs one block
 * read, unless its Bloom filter says the key is absent, which a filter gets wrong with probability `fpr`.
 * Lookups check the memtable first, then the runs from newest to oldest, stopping at the first hit.
 */
export function readCost(state: LsmState, bloomBits: number): ReadCost {
  const fpr = bloomFpr(bloomBits);
  const runs = state.levels.flat();
  let total = 0;
  let counted = 0;
  for (const key of state.sample) {
    let cost = 0;
    let found = false;
    for (const run of runs) {
      if (contains(run, key)) {
        cost += 1;
        found = true;
        break;
      }
      cost += fpr;
    }
    // Keys still in the memtable cost nothing to read.
    total += found ? cost : 0;
    counted++;
  }
  return { hit: counted ? total / counted : 0, miss: runs.length * fpr, runs: runs.length };
}

/** Records stored on disk divided by the live records. */
export function spaceAmplification(state: LsmState): number {
  let stored = 0;
  for (const level of state.levels) for (const run of level) stored += run.length;
  return state.liveKeys ? (stored + state.memtable) / state.liveKeys : 1;
}

export const PAGE_BYTES = 4096;
export const BTREE_FILL = 0.7;

/**
 * A simple B-tree model. Every random update rewrites the whole page that holds its record, plus a record
 * in the write-ahead log. Pages are about 70% full on average after random inserts, and internal pages are
 * assumed to be cached, so a lookup reads one leaf page from disk.
 */
export function btreeStats(liveKeys: number, recordBytes: number) {
  const perLeaf = Math.max(1, Math.floor((PAGE_BYTES * BTREE_FILL) / recordBytes));
  const fanout = Math.floor((PAGE_BYTES * BTREE_FILL) / 16);
  const leaves = Math.max(1, Math.ceil(liveKeys / perLeaf));
  const height = 1 + Math.max(0, Math.ceil(Math.log(leaves) / Math.log(fanout)));
  return {
    writeAmp: Math.max(1, PAGE_BYTES / recordBytes) + 1,
    spaceAmp: 1 / BTREE_FILL,
    reads: 1,
    height,
  };
}
