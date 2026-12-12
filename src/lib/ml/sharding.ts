/*
 * Assigning keys to nodes, for the sharding lab: hash mod N, a fixed number of partitions handed out to
 * nodes, and consistent hashing on a ring with virtual nodes. Hashes are 32-bit, from MurmurHash3's
 * finaliser, which mixes bits well enough for this purpose.
 */

export type Strategy = 'mod' | 'partitions' | 'ring';

export function mix32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/** Hash of key k (keys are integers 0, 1, 2, …). */
export function keyHash(k: number): number {
  return mix32(k * 2654435761 + 0x9e3779b9);
}

/** Hash of the i-th virtual node of node `node`. */
export function pointHash(node: number, i: number): number {
  return mix32(mix32(node * 0x632be5ab + 0x1b873593) ^ (i * 0x27d4eb2d + 0x165667b1));
}

export const PARTITIONS = 256;

export interface Ring {
  /** Sorted point hashes. */
  points: Uint32Array;
  /** Owner node of each point. */
  owners: Int32Array;
}

export function buildRing(nodes: number, vnodes: number): Ring {
  const pts: [number, number][] = [];
  for (let n = 0; n < nodes; n++) for (let i = 0; i < vnodes; i++) pts.push([pointHash(n, i), n]);
  pts.sort((a, b) => a[0] - b[0]);
  return { points: Uint32Array.from(pts.map((p) => p[0])), owners: Int32Array.from(pts.map((p) => p[1])) };
}

/** The first point at or after the key's hash, wrapping around the ring. */
export function ringLookup(ring: Ring, hash: number): number {
  const pts = ring.points;
  let lo = 0;
  let hi = pts.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid] < hash) lo = mid + 1;
    else hi = mid;
  }
  return ring.owners[lo === pts.length ? 0 : lo];
}

/**
 * Owners of the fixed partitions as nodes join one at a time. Each new node takes an equal share of the
 * partitions, stolen one at a time from whichever node currently holds the most, so only those move.
 */
export function partitionOwners(nodes: number): Int32Array {
  const owner = new Int32Array(PARTITIONS);
  const counts = [PARTITIONS];
  for (let n = 1; n < nodes; n++) {
    const take = Math.floor(PARTITIONS / (n + 1));
    counts.push(0);
    for (let t = 0; t < take; t++) {
      let donor = 0;
      for (let d = 1; d < n; d++) if (counts[d] > counts[donor]) donor = d;
      // Give away the donor's highest-numbered partition.
      for (let p = PARTITIONS - 1; p >= 0; p--) {
        if (owner[p] === donor) {
          owner[p] = n;
          break;
        }
      }
      counts[donor]--;
      counts[n]++;
    }
  }
  return owner;
}

/** Node of each key 0..keys-1 under a strategy with `nodes` nodes. */
export function assign(strategy: Strategy, keys: number, nodes: number, vnodes: number): Int32Array {
  const out = new Int32Array(keys);
  if (strategy === 'mod') {
    for (let k = 0; k < keys; k++) out[k] = keyHash(k) % nodes;
  } else if (strategy === 'partitions') {
    const owner = partitionOwners(nodes);
    for (let k = 0; k < keys; k++) out[k] = owner[keyHash(k) % PARTITIONS];
  } else {
    const ring = buildRing(nodes, vnodes);
    for (let k = 0; k < keys; k++) out[k] = ringLookup(ring, keyHash(k));
  }
  return out;
}

export function movedShare(before: Int32Array, after: Int32Array): number {
  let moved = 0;
  for (let i = 0; i < before.length; i++) if (before[i] !== after[i]) moved++;
  return before.length ? moved / before.length : 0;
}

/**
 * Load per node, as a share of all requests. Every key gets the same traffic, except that one hot key
 * (key 0) gets `hotShare` of all requests. Salting spreads the hot key over `salt` sub-keys (keys
 * `keys`, `keys + 1`, …), each placed by the same strategy.
 */
export function nodeLoads(strategy: Strategy, keys: number, nodes: number, vnodes: number, hotShare: number, salt: number): number[] {
  const owners = assign(strategy, keys + salt, nodes, vnodes);
  const load = new Array<number>(nodes).fill(0);
  const cold = (1 - hotShare) / keys;
  for (let k = 0; k < keys; k++) load[owners[k]] += cold;
  if (hotShare > 0) {
    if (salt <= 1) load[owners[0]] += hotShare;
    else for (let s = 0; s < salt; s++) load[owners[keys + s]] += hotShare / salt;
  }
  return load;
}
