import { describe, expect, it } from 'vitest';
import { leaderTrial, quorumTrial, summarise } from '@/lib/ml/replication';

const leader = (over: Partial<Parameters<typeof leaderTrial>[0]> = {}) => (rng: Parameters<typeof leaderTrial>[1]) =>
  leaderTrial({ followers: 3, meanLag: 20, syncFollower: false, readYourWrites: false, gap: 0, ...over }, rng);
const quorum = (over: Partial<Parameters<typeof quorumTrial>[0]> = {}) => (rng: Parameters<typeof quorumTrial>[1]) =>
  quorumTrial({ n: 3, w: 1, r: 1, down: 0, meanDelay: 5, gap: 0, ...over }, rng);

describe('replication lag', () => {
  it('makes reads from lagging followers stale, less so as time passes', () => {
    const now = summarise(leader(), 4000, 1).stale;
    const later = summarise(leader({ gap: 50 }), 4000, 1).stale;
    // Three of four replicas are followers, and almost none has the write at once.
    expect(now).toBeGreaterThan(0.65);
    expect(now).toBeLessThan(0.8);
    expect(later).toBeLessThan(0.1);
  });

  it('never shows the writer a stale read when its reads go to the leader', () => {
    expect(summarise(leader({ readYourWrites: true }), 2000, 2).stale).toBe(0);
  });

  it('makes writes slower with a synchronous follower', () => {
    const async = summarise(leader(), 2000, 3);
    const sync = summarise(leader({ syncFollower: true }), 2000, 3);
    expect(async.writeMedian).toBeLessThan(3);
    expect(sync.writeMedian).toBeGreaterThan(10);
    expect(sync.writeP99).toBeGreaterThan(3 * sync.writeMedian);
    expect(sync.stale).toBeLessThan(async.stale);
  });
});

describe('quorums', () => {
  it('never reads stale data when w + r > n', () => {
    for (const [n, w, r] of [[3, 2, 2], [3, 3, 1], [5, 3, 3], [5, 1, 5]]) expect(summarise(quorum({ n, w, r }), 2000, 4).stale).toBe(0);
  });

  it('reads stale data sometimes when w + r <= n, less often after a wait', () => {
    const now = summarise(quorum(), 4000, 5).stale;
    const later = summarise(quorum({ gap: 20 }), 4000, 5).stale;
    expect(now).toBeGreaterThan(0.1);
    expect(later).toBeLessThan(0.02);
  });

  it('becomes unavailable when fewer than w or r replicas are up', () => {
    expect(summarise(quorum({ w: 2, r: 2, down: 1 }), 500, 6).available).toBe(1);
    expect(summarise(quorum({ w: 2, r: 2, down: 2 }), 500, 6).available).toBe(0);
    expect(summarise(quorum({ w: 1, r: 1, down: 2 }), 500, 6).available).toBe(1);
  });

  it('makes bigger quorums slower', () => {
    const small = summarise(quorum({ n: 5, w: 1, r: 1 }), 2000, 7);
    const big = summarise(quorum({ n: 5, w: 5, r: 1 }), 2000, 7);
    expect(big.writeMedian).toBeGreaterThan(2 * small.writeMedian);
  });
});
