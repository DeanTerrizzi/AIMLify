/**
 * Seeded pseudo-random numbers so simulations are reproducible ("same seed, same paths").
 */

export function randomSeed(): number {
  return Math.floor(Math.random() * 2 ** 31);
}

/** mulberry32: tiny, fast, good-quality 32-bit generator. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Random {
  readonly seed: number;
  private gen: () => number;
  private spare: number | null = null;

  constructor(seed: number = randomSeed()) {
    this.seed = seed;
    this.gen = mulberry32(seed);
  }

  /** Uniform on [0, 1). */
  next(): number {
    return this.gen();
  }

  uniform(a = 0, b = 1): number {
    return a + (b - a) * this.gen();
  }

  /** Integer in [lo, hi] inclusive. */
  int(lo: number, hi: number): number {
    return lo + Math.floor(this.gen() * (hi - lo + 1));
  }

  /** Standard normal via the polar Box–Muller method (with a cached spare). */
  normal(mu = 0, sigma = 1): number {
    if (this.spare !== null) {
      const z = this.spare;
      this.spare = null;
      return mu + sigma * z;
    }
    let u: number, v: number, s: number;
    do {
      u = this.gen() * 2 - 1;
      v = this.gen() * 2 - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const m = Math.sqrt((-2 * Math.log(s)) / s);
    this.spare = v * m;
    return mu + sigma * u * m;
  }

  bernoulli(p: number): number {
    return this.gen() < p ? 1 : 0;
  }

  exponential(lambda = 1): number {
    return -Math.log(1 - this.gen()) / lambda;
  }

  poisson(lambda: number): number {
    if (lambda > 60) return Math.max(0, Math.round(this.normal(lambda, Math.sqrt(lambda))));
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= this.gen();
    } while (p > L);
    return k - 1;
  }

  /** Gamma(shape, 1) via Marsaglia–Tsang. */
  gamma(shape: number): number {
    if (shape < 1) {
      const u = this.gen();
      return this.gamma(1 + shape) * Math.pow(u, 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x: number, v: number;
      do {
        x = this.normal();
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = this.gen();
      if (u < 1 - 0.0331 * x ** 4) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  /** Student-t with nu degrees of freedom (unit scale, variance nu/(nu-2)). */
  studentT(nu: number): number {
    const chi2 = 2 * this.gamma(nu / 2);
    return this.normal() / Math.sqrt(chi2 / nu);
  }

  dice(sides = 6): number {
    return this.int(1, sides);
  }

  choice<T>(items: readonly T[]): T {
    return items[Math.floor(this.gen() * items.length)];
  }

  shuffle<T>(items: readonly T[]): T[] {
    const a = items.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(this.gen() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
}
