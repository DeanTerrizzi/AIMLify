import { Random } from '@/lib/random';

/*
 * Replication lag and quorums, for the replication lab. Times are in milliseconds. Every network hop and
 * the work of applying a write take a small fixed cost plus an exponentially distributed delay.
 */

export interface LeaderParams {
  followers: number;
  /** Mean replication delay from the leader to each follower. */
  meanLag: number;
  /** Wait for the first follower before acknowledging the write (semi-synchronous replication). */
  syncFollower: boolean;
  /** Send this user's reads to the leader, so they always see their own writes. */
  readYourWrites: boolean;
  /** Time from the acknowledgement of the write to the read. */
  gap: number;
}

export interface QuorumParams {
  n: number;
  w: number;
  r: number;
  /** Replicas that are down. They never apply writes or answer reads. */
  down: number;
  /** Mean one-way delay between the client and each replica. */
  meanDelay: number;
  gap: number;
}

export interface Trial {
  /** When each replica applied the write (Infinity if it is down). Replica 0 is the leader in leader mode. */
  apply: number[];
  /** When the write was acknowledged to the client (Infinity if too few replicas were up). */
  ack: number;
  /** When the read was sent. */
  readAt: number;
  /** When the read reached each replica (Infinity for replicas it never reached or that are down). */
  readArrive: number[];
  /** Replicas whose answers the read used. */
  used: number[];
  /** Did the read see the write? False when the read failed. */
  fresh: boolean;
  /** Did the write and the read both succeed? */
  ok: boolean;
  readLatency: number;
}

function hop(rng: Random, mean: number): number {
  return 0.5 + -Math.log(1 - rng.next()) * mean;
}

export function leaderTrial(p: LeaderParams, rng: Random): Trial {
  const replicas = p.followers + 1;
  // The leader commits the write locally, then streams it to the followers.
  const commit = hop(rng, 1);
  const apply = [commit];
  for (let i = 1; i < replicas; i++) apply.push(commit + hop(rng, p.meanLag));
  const ack = p.syncFollower && p.followers > 0 ? apply[1] : commit;
  const readAt = ack + p.gap;
  const target = p.readYourWrites ? 0 : Math.floor(rng.next() * replicas);
  const readArrive = apply.map((_, i) => (i === target ? readAt : Infinity));
  return { apply, ack, readAt, readArrive, used: [target], fresh: apply[target] <= readAt, ok: true, readLatency: 0 };
}

export function quorumTrial(p: QuorumParams, rng: Random): Trial {
  const live = p.n - p.down;
  const apply: number[] = [];
  const acks: number[] = [];
  for (let i = 0; i < p.n; i++) {
    if (i >= live) {
      apply.push(Infinity);
      continue;
    }
    const t = hop(rng, p.meanDelay);
    apply.push(t);
    acks.push(t + hop(rng, p.meanDelay));
  }
  acks.sort((a, b) => a - b);
  const ack = live >= p.w ? acks[p.w - 1] : Infinity;
  const readAt = Number.isFinite(ack) ? ack + p.gap : p.gap;
  const readArrive: number[] = [];
  const answers: { i: number; at: number }[] = [];
  for (let i = 0; i < p.n; i++) {
    if (i >= live) {
      readArrive.push(Infinity);
      continue;
    }
    const arrive = readAt + hop(rng, p.meanDelay);
    readArrive.push(arrive);
    answers.push({ i, at: arrive + hop(rng, p.meanDelay) });
  }
  answers.sort((a, b) => a.at - b.at);
  const ok = Number.isFinite(ack) && live >= p.r;
  const used = ok ? answers.slice(0, p.r).map((a) => a.i) : [];
  const fresh = ok && used.some((i) => apply[i] <= readArrive[i]);
  return { apply, ack, readAt, readArrive, used, fresh, ok, readLatency: ok ? answers[p.r - 1].at - readAt : Infinity };
}

export interface ReplicationSummary {
  /** Share of successful reads that missed the write. */
  stale: number;
  /** Share of trials in which the write and the read both succeeded. */
  available: number;
  writeMedian: number;
  writeP99: number;
  readMedian: number;
}

function quantile(sorted: number[], q: number): number {
  if (!sorted.length) return NaN;
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function summarise(trial: (rng: Random) => Trial, trials: number, seed: number): ReplicationSummary {
  const rng = new Random(seed);
  let ok = 0;
  let stale = 0;
  const writes: number[] = [];
  const reads: number[] = [];
  for (let t = 0; t < trials; t++) {
    const tr = trial(rng);
    if (!tr.ok) continue;
    ok++;
    if (!tr.fresh) stale++;
    writes.push(tr.ack);
    reads.push(tr.readLatency);
  }
  writes.sort((a, b) => a - b);
  reads.sort((a, b) => a - b);
  return {
    stale: ok ? stale / ok : NaN,
    available: ok / trials,
    writeMedian: quantile(writes, 0.5),
    writeP99: quantile(writes, 0.99),
    readMedian: quantile(reads, 0.5),
  };
}
