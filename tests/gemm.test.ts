import { describe, expect, it } from 'vitest';
import { GEMM_GPU, RIDGE, bestTile, planGemm } from '@/lib/ml/gemm';

describe('tiled matrix multiplication model', () => {
  it('reloads each input once per tile in the other direction', () => {
    const p = planGemm(1024, 1024, 1024, 64);
    expect(p.tiles).toBe(256);
    expect(p.bytes).toBe(4 * (1024 * 1024 * 16 * 2 + 1024 * 1024));
    expect(p.bytes / p.minBytes).toBeCloseTo(11, 5);
  });

  it('raises the arithmetic intensity in proportion to the tile size', () => {
    const naive = planGemm(4096, 4096, 4096, 1);
    expect(naive.intensity).toBeCloseTo(0.25, 2);
    for (const t of [8, 32, 128]) expect(planGemm(4096, 4096, 4096, t).intensity).toBeCloseTo(t / 4, 0);
  });

  it('runs a naive kernel at a few per cent of peak and a well-tiled one near peak', () => {
    const naive = planGemm(4096, 4096, 4096, 1);
    expect(naive.achieved / GEMM_GPU.peak).toBeLessThan(0.03);
    expect(naive.bound).toBe('memory');
    const tiled = planGemm(4096, 4096, 4096, 64);
    expect(tiled.achieved / GEMM_GPU.peak).toBeGreaterThan(0.9);
    expect(tiled.bound).toBe('compute');
    expect(tiled.intensity).toBeGreaterThan(RIDGE);
  });

  it('rejects tiles too big for the register file', () => {
    expect(planGemm(4096, 4096, 4096, 256).fits).toBe(false);
    expect(planGemm(4096, 4096, 4096, 128).fits).toBe(true);
  });

  it('prefers smaller tiles for small matrices, because big tiles leave SMs idle', () => {
    const big = planGemm(1024, 1024, 1024, 128);
    expect(big.tiles).toBe(64);
    expect(big.busy).toBeCloseTo(64 / 108, 5);
    expect(bestTile(1024, 1024, 1024)).toBeLessThan(128);
    expect(bestTile(8192, 8192, 8192)).toBeGreaterThanOrEqual(64);
  });

  it('keeps skinny products memory-bound, whatever the tile', () => {
    for (const t of [8, 32, 128]) {
      const p = planGemm(8, 4096, 4096, t);
      expect(p.achieved / GEMM_GPU.peak).toBeLessThan(0.35);
      expect(p.intensity).toBeLessThan(RIDGE);
    }
  });
});
