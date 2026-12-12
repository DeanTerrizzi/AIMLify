/** Linear algebra behind the fine-tuning labs: a small SVD, best low-rank approximations and LoRA parameter counts. */

export interface SVDResult {
  /** m × p matrix whose columns are the left singular vectors (p = min(m, n)). */
  U: number[][];
  /** The p singular values, largest first. */
  S: number[];
  /** n × p matrix whose columns are the right singular vectors. */
  V: number[][];
}

/**
 * Singular value decomposition A = U · diag(S) · Vᵀ by one-sided Jacobi rotations: keep rotating pairs of
 * columns until every pair is orthogonal. The column lengths are then the singular values. Slow for big
 * matrices but simple and accurate, and a 64 × 64 matrix takes a few milliseconds.
 * Columns of U that belong to zero singular values are left as zeros.
 */
export function svd(A: readonly (readonly number[])[], tol = 1e-12, maxSweeps = 50): SVDResult {
  const m0 = A.length;
  const n0 = A[0]?.length ?? 0;
  // Work on the tall orientation so there are at most as many columns as rows.
  const flip = m0 < n0;
  const m = flip ? n0 : m0;
  const n = flip ? m0 : n0;
  const cols = Array.from({ length: n }, (_, j) => {
    const c = new Float64Array(m);
    for (let i = 0; i < m; i++) c[i] = flip ? A[j][i] : A[i][j];
    return c;
  });
  const rot = Array.from({ length: n }, (_, j) => {
    const v = new Float64Array(n);
    v[j] = 1;
    return v;
  });
  let total = 0;
  for (const c of cols) for (let i = 0; i < m; i++) total += c[i] * c[i];
  const floor = total * 1e-30;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false;
    for (let p = 0; p < n - 1; p++) {
      const a = cols[p];
      for (let q = p + 1; q < n; q++) {
        const b = cols[q];
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let i = 0; i < m; i++) {
          alpha += a[i] * a[i];
          beta += b[i] * b[i];
          gamma += a[i] * b[i];
        }
        if (alpha <= floor || beta <= floor || Math.abs(gamma) <= tol * Math.sqrt(alpha * beta)) continue;
        rotated = true;
        // The rotation angle that makes columns p and q orthogonal.
        const zeta = (beta - alpha) / (2 * gamma);
        const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;
        for (let i = 0; i < m; i++) {
          const x = a[i];
          const y = b[i];
          a[i] = c * x - s * y;
          b[i] = s * x + c * y;
        }
        const vp = rot[p];
        const vq = rot[q];
        for (let i = 0; i < n; i++) {
          const x = vp[i];
          const y = vq[i];
          vp[i] = c * x - s * y;
          vq[i] = s * x + c * y;
        }
      }
    }
    if (!rotated) break;
  }

  const norms = cols.map((c) => Math.sqrt(c.reduce((acc, x) => acc + x * x, 0)));
  const order = norms.map((_, j) => j).sort((x, y) => norms[y] - norms[x]);
  const S = order.map((j) => norms[j]);
  const left = order.map((j) => Array.from(cols[j], (x) => (norms[j] > 0 ? x / norms[j] : 0)));
  const right = order.map((j) => Array.from(rot[j]));
  const asColumns = (vectors: number[][], rows: number) => Array.from({ length: rows }, (_, i) => vectors.map((v) => v[i]));
  return flip ? { U: asColumns(right, m0), S, V: asColumns(left, n0) } : { U: asColumns(left, m0), S, V: asColumns(right, n0) };
}

/** The best rank-r approximation of a decomposed matrix (the Eckart–Young theorem): keep its r strongest directions. */
export function lowRank({ U, S, V }: SVDResult, r: number): number[][] {
  const m = U.length;
  const n = V.length;
  const out = Array.from({ length: m }, () => new Array<number>(n).fill(0));
  for (let j = 0; j < Math.min(r, S.length); j++) {
    for (let i = 0; i < m; i++) {
      const u = U[i][j] * S[j];
      if (u === 0) continue;
      const row = out[i];
      for (let c = 0; c < n; c++) row[c] += u * V[c][j];
    }
  }
  return out;
}

/** Share of a matrix's squared Frobenius norm (its "energy") held by its r largest singular values. */
export function energyCaptured(S: readonly number[], r: number): number {
  let top = 0;
  let all = 0;
  S.forEach((s, i) => {
    all += s * s;
    if (i < r) top += s * s;
  });
  return all > 0 ? top / all : 1;
}

/** The smallest rank whose best approximation captures at least `share` of the energy. */
export function rankFor(S: readonly number[], share: number): number {
  for (let r = 1; r <= S.length; r++) if (energyCaptured(S, r) >= share - 1e-12) return r;
  return S.length;
}

/** Trainable parameters LoRA adds to one d_out × d_in matrix at rank r: B is d_out × r and A is r × d_in. */
export const loraParams = (dOut: number, dIn: number, r: number) => r * (dOut + dIn);
