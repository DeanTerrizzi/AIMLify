/**
 * Diffusion on 2-D point clouds. With a finite training set the optimal denoiser has a closed form
 * (a softmax-weighted average of the training points), so the lab runs real diffusion sampling
 * without a neural network, and shows why a perfect denoiser memorises its training data.
 */
import { Random } from '../random';
import type { Vec2 } from './models';

export type Shape2D = 'spiral' | 'moons' | 'ring' | 'smile';

export function makeShape(kind: Shape2D, n: number, rng: Random): Vec2[] {
  const pts: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    if (kind === 'spiral') {
      const t = rng.uniform(0.2, 1);
      const a = t * 3 * Math.PI;
      pts.push([t * Math.cos(a) * 1.4 + rng.normal(0, 0.03), t * Math.sin(a) * 1.4 + rng.normal(0, 0.03)]);
    } else if (kind === 'moons') {
      const a = rng.uniform(0, Math.PI);
      pts.push(i % 2 ? [Math.cos(a) - 0.5 + rng.normal(0, 0.04), Math.sin(a) - 0.25 + rng.normal(0, 0.04)] : [0.5 - Math.cos(a) + rng.normal(0, 0.04), 0.25 - Math.sin(a) + rng.normal(0, 0.04)]);
    } else if (kind === 'ring') {
      const a = rng.uniform(0, 2 * Math.PI);
      pts.push([Math.cos(a) * 1.1 + rng.normal(0, 0.04), Math.sin(a) * 1.1 + rng.normal(0, 0.04)]);
    } else {
      const part = i % 5;
      if (part < 3) {
        const a = rng.uniform(Math.PI * 1.15, Math.PI * 1.85);
        pts.push([Math.cos(a) * 0.9 + rng.normal(0, 0.03), Math.sin(a) * 0.9 + 0.1 + rng.normal(0, 0.03)]);
      } else {
        pts.push([(part === 3 ? -0.45 : 0.45) + rng.normal(0, 0.06), 0.55 + rng.normal(0, 0.06)]);
      }
    }
  }
  return pts;
}

/** Cosine noise schedule (Nichol & Dhariwal, 2021): ᾱ(t) for t in [0, 1]. */
export function alphaBar(t: number, s = 0.008): number {
  const f = (u: number) => Math.cos(((u + s) / (1 + s)) * (Math.PI / 2)) ** 2;
  return Math.min(0.9999, Math.max(1e-5, f(t) / f(0)));
}

/** Forward process: x_t = √ᾱ x₀ + √(1 − ᾱ) ε. */
export function noisy(x0: Vec2, t: number, eps: Vec2): Vec2 {
  const a = alphaBar(t);
  return [Math.sqrt(a) * x0[0] + Math.sqrt(1 - a) * eps[0], Math.sqrt(a) * x0[1] + Math.sqrt(1 - a) * eps[1]];
}

/**
 * The best possible prediction of x₀ given x_t under the empirical data distribution:
 * E[x₀ | x_t] = Σᵢ wᵢ xᵢ with wᵢ ∝ exp(−‖x_t − √ᾱ xᵢ‖² / (2(1 − ᾱ))). `blur` widens the kernel,
 * which behaves like a smoother (less memorising) learned denoiser.
 */
export function idealDenoise(xt: Vec2, t: number, data: readonly Vec2[], blur = 1): Vec2 {
  const a = alphaBar(t);
  const sa = Math.sqrt(a);
  const v = (1 - a) * blur * blur + 1e-6;
  let mx = -Infinity;
  const logw = data.map((d) => {
    const lw = -((xt[0] - sa * d[0]) ** 2 + (xt[1] - sa * d[1]) ** 2) / (2 * v);
    if (lw > mx) mx = lw;
    return lw;
  });
  let z = 0;
  let x = 0;
  let y = 0;
  for (let i = 0; i < data.length; i++) {
    const w = Math.exp(logw[i] - mx);
    z += w;
    x += w * data[i][0];
    y += w * data[i][1];
  }
  return [x / z, y / z];
}

/** Deterministic DDIM sampling from pure noise. Returns every intermediate state of every particle. */
export function ddimSample(data: readonly Vec2[], particles: number, steps: number, rng: Random, blur = 1): Vec2[][] {
  let xs: Vec2[] = Array.from({ length: particles }, () => [rng.normal(0, 1), rng.normal(0, 1)] as Vec2);
  const history: Vec2[][] = [xs];
  for (let k = steps; k >= 1; k--) {
    const t = k / steps;
    const tPrev = (k - 1) / steps;
    const a = alphaBar(t);
    const aPrev = k === 1 ? 1 : alphaBar(tPrev);
    xs = xs.map((x) => {
      const x0 = idealDenoise(x, t, data, blur);
      const eps: Vec2 = [(x[0] - Math.sqrt(a) * x0[0]) / Math.sqrt(1 - a), (x[1] - Math.sqrt(a) * x0[1]) / Math.sqrt(1 - a)];
      return [Math.sqrt(aPrev) * x0[0] + Math.sqrt(1 - aPrev) * eps[0], Math.sqrt(aPrev) * x0[1] + Math.sqrt(1 - aPrev) * eps[1]] as Vec2;
    });
    history.push(xs);
  }
  return history;
}
