/*
 * A simple performance model of a tiled matrix multiplication C = A·B (A is M × K, B is K × N), for the
 * tiled-matmul lab. Each thread block computes one T × T tile of C, streaming the matching row panel of A
 * and column panel of B through shared memory. The GPU is modelled on an A100 doing fp32 arithmetic on its
 * ordinary cores, the classic setting for learning tiling; tensor cores need still more reuse.
 */

export const GEMM_GPU = {
  sms: 108,
  /** fp32 FLOP/s on the ordinary cores. */
  peak: 19.5e12,
  /** HBM bytes per second. */
  bandwidth: 1.555e12,
  smemPerSM: 164 * 1024,
  regsPerSM: 256 * 1024,
  /** Fixed cost of launching and setting up a kernel, in seconds. */
  launch: 3e-6,
};

export const BYTES = 4;
/** Depth of each slice of the panels staged through shared memory. */
export const TILE_K = 16;
export const TILES = [1, 4, 8, 16, 32, 64, 128, 256];

export const RIDGE = GEMM_GPU.peak / GEMM_GPU.bandwidth;

export interface GemmPlan {
  M: number;
  N: number;
  K: number;
  tile: number;
  tilesM: number;
  tilesN: number;
  tiles: number;
  waves: number;
  /** Share of SM time spent on tiles, after the last, partly empty wave. */
  busy: number;
  flops: number;
  /** Bytes moved between HBM and the SMs. */
  bytes: number;
  /** Bytes if every input were read once and the output written once. */
  minBytes: number;
  intensity: number;
  smem: number;
  regs: number;
  fits: boolean;
  /** Seconds, or NaN if the tile doesn't fit. */
  time: number;
  /** FLOP/s achieved. */
  achieved: number;
  /** Which roof the intensity puts it under, on the roofline. Idle SMs can slow it further. */
  bound: 'memory' | 'compute';
}

export function planGemm(M: number, N: number, K: number, tile: number): GemmPlan {
  const g = GEMM_GPU;
  const tilesM = Math.ceil(M / tile);
  const tilesN = Math.ceil(N / tile);
  const tiles = tilesM * tilesN;
  const flops = 2 * M * N * K;
  // Every tile in a column of tiles reloads the same panel of B, and every tile in a row reloads A's panel.
  const bytes = BYTES * (M * K * tilesN + K * N * tilesM + M * N);
  const minBytes = BYTES * (M * K + K * N + M * N);
  const smem = tile === 1 ? 0 : 2 * tile * TILE_K * BYTES;
  // The accumulators for the tile, plus about half as much again for operands and addresses.
  const regs = 1.5 * tile * tile * BYTES;
  const fits = smem <= g.smemPerSM && regs <= 0.75 * g.regsPerSM;
  const waves = Math.ceil(tiles / g.sms);
  const busy = tiles / (waves * g.sms);

  // Tiles are clipped at the matrix's edges. In each wave, every SM works on one tile with its own arithmetic
  // units, while all the SMs share the memory bandwidth.
  const tm = Math.min(tile, M);
  const tn = Math.min(tile, N);
  const tileFlops = 2 * tm * tn * K;
  const tileBytes = BYTES * (tm * K + K * tn + tm * tn);
  const waveTime = (n: number) => Math.max(tileFlops / (g.peak / g.sms), (n * tileBytes) / g.bandwidth);
  const full = Math.floor(tiles / g.sms);
  const rest = tiles - full * g.sms;
  const time = fits ? g.launch + full * waveTime(g.sms) + (rest ? waveTime(rest) : 0) : NaN;
  const intensity = flops / bytes;
  return {
    M,
    N,
    K,
    tile,
    tilesM,
    tilesN,
    tiles,
    waves,
    busy,
    flops,
    bytes,
    minBytes,
    intensity,
    smem,
    regs,
    fits,
    time,
    achieved: fits ? flops / time : NaN,
    bound: intensity >= RIDGE ? 'compute' : 'memory',
  };
}

/** The best tile size for a shape, by achieved speed. */
export function bestTile(M: number, N: number, K: number): number {
  let best = TILES[0];
  let bestSpeed = -Infinity;
  for (const t of TILES) {
    const p = planGemm(M, N, K, t);
    if (p.fits && p.achieved > bestSpeed) {
      best = t;
      bestSpeed = p.achieved;
    }
  }
  return best;
}
