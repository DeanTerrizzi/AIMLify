/*
 * The memory of one training step through a chain of layers, with and without activation checkpointing, for
 * the checkpointing lab. Memory is counted in activations: one layer's output for the whole batch. A layer's
 * forward pass takes 1 unit of time and its backward pass 2, roughly the ratio of their arithmetic.
 *
 * Activation 0 is the input and activation i is layer i's output. The backward pass of layer i needs the
 * activation that went into it, i − 1. The last activation feeds the loss straight away.
 */

export type OpKind = 'forward' | 'recompute' | 'backward';

export interface Op {
  kind: OpKind;
  layer: number;
  start: number;
  end: number;
}

/** Saved for the backward pass, a checkpoint, freed as soon as the next layer has used it, or recomputed. */
export type LifeKind = 'saved' | 'checkpoint' | 'transient' | 'recomputed';

export interface Life {
  index: number;
  from: number;
  to: number;
  kind: LifeKind;
}

export interface Schedule {
  layers: number;
  ops: Op[];
  lives: Life[];
  /** Activations in memory during each op. */
  memory: number[];
  peak: number;
  /** Total time, in units of one layer's forward pass. */
  time: number;
  recomputed: number;
  checkpoints: number;
}

export const FORWARD_COST = 1;
export const BACKWARD_COST = 2;

/**
 * One forward and backward pass. With `every` = k, only every k-th activation is kept during the forward
 * pass, together with the inputs of the last segment, whose backward pass comes first. Each earlier segment
 * is recomputed from its checkpoint just before its backward pass. `null` keeps everything.
 */
export function trainingStep(layers: number, every: number | null): Schedule {
  const L = layers;
  const k = every === null ? L : Math.max(1, Math.min(L, Math.round(every)));
  const segments = Math.ceil(L / k);
  const lastStart = (segments - 1) * k; // the last segment's layers are lastStart + 1 .. L
  const isCheckpoint = (i: number) => every !== null && k < L && i % k === 0 && i < L;
  const kept = (i: number) => i < L && (i % k === 0 || i >= lastStart);

  const ops: Op[] = [];
  const lives: Life[] = [];
  const born = new Array<number>(L + 1).fill(0);
  let t = 0;
  const run = (kind: OpKind, layer: number) => {
    const cost = kind === 'backward' ? BACKWARD_COST : FORWARD_COST;
    ops.push({ kind, layer, start: t, end: t + cost });
    t += cost;
    return ops[ops.length - 1];
  };

  // Forward pass. Activations that aren't kept are freed once the next layer has read them.
  for (let i = 1; i <= L; i++) {
    const op = run('forward', i);
    born[i] = op.start;
    if (!kept(i - 1)) lives.push({ index: i - 1, from: born[i - 1], to: op.end, kind: 'transient' });
  }
  lives.push({ index: L, from: born[L], to: t, kind: 'transient' });

  // Backward pass, one segment at a time from the end.
  let recomputed = 0;
  for (let s = segments - 1; s >= 0; s--) {
    const lo = s * k + 1;
    const hi = Math.min((s + 1) * k, L);
    const recomputedBorn = new Map<number, number>();
    if (s !== segments - 1) {
      for (let i = lo; i < hi; i++) {
        recomputedBorn.set(i, run('recompute', i).start);
        recomputed++;
      }
    }
    for (let i = hi; i >= lo; i--) {
      const op = run('backward', i);
      const input = i - 1;
      if (recomputedBorn.has(input)) lives.push({ index: input, from: recomputedBorn.get(input)!, to: op.end, kind: 'recomputed' });
      else lives.push({ index: input, from: born[input], to: op.end, kind: isCheckpoint(input) ? 'checkpoint' : 'saved' });
    }
  }

  const memory = ops.map((op) => lives.filter((l) => l.from < op.end && l.to > op.start).length);
  return {
    layers: L,
    ops,
    lives,
    memory,
    peak: Math.max(...memory),
    time: t,
    recomputed,
    checkpoints: Array.from({ length: L }, (_, i) => i).filter(isCheckpoint).length,
  };
}

/** The checkpoint interval with the lowest peak memory, preferring less recomputation on ties. */
export function bestInterval(layers: number): number {
  let best = 1;
  let bestPeak = Infinity;
  let bestTime = Infinity;
  for (let k = 1; k <= layers; k++) {
    const s = trainingStep(layers, k);
    if (s.peak < bestPeak || (s.peak === bestPeak && s.time < bestTime)) {
      best = k;
      bestPeak = s.peak;
      bestTime = s.time;
    }
  }
  return best;
}
