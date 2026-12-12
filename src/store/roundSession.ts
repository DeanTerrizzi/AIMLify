import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import { durableStorage } from '@/lib/platform';

/**
 * The coding round being worked on (or just finished). Persisted, so leaving the page doesn't lose it;
 * the clock keeps running from `startedAt`, as in a real interview.
 */
export interface RoundSession {
  format: string;
  status: 'active' | 'review';
  startedAt: number;
  deadline: number;
  problemIds: string[];
  drafts: Record<string, string>;
  /** Problem id → milliseconds after the start when its hidden tests first passed. */
  passedAfter: Record<string, number>;
  runs: Record<string, number>;
  current: number;
  finishedAt?: number;
}

interface RoundSessionState {
  session: RoundSession | null;
  start(format: string, problemIds: string[], minutes: number): void;
  setDraft(problemId: string, code: string): void;
  recordRun(problemId: string, passed: boolean): void;
  go(index: number): void;
  finish(): void;
  clear(): void;
}

const update = (s: RoundSessionState, patch: Partial<RoundSession>) => (s.session ? { session: { ...s.session, ...patch } } : {});

export const useRoundSession = create<RoundSessionState>()(
  persist(
    (set) => ({
      session: null,
      start(format, problemIds, minutes) {
        const now = Date.now();
        set({ session: { format, status: 'active', startedAt: now, deadline: now + minutes * 60_000, problemIds, drafts: {}, passedAfter: {}, runs: {}, current: 0 } });
      },
      setDraft(problemId, code) {
        set((s) => update(s, { drafts: { ...s.session?.drafts, [problemId]: code } }));
      },
      recordRun(problemId, passed) {
        set((s) => {
          if (!s.session) return {};
          const runs = { ...s.session.runs, [problemId]: (s.session.runs[problemId] ?? 0) + 1 };
          const passedAfter = passed && s.session.passedAfter[problemId] === undefined ? { ...s.session.passedAfter, [problemId]: Date.now() - s.session.startedAt } : s.session.passedAfter;
          return update(s, { runs, passedAfter });
        });
      },
      go(index) {
        set((s) => update(s, { current: index }));
      },
      finish() {
        set((s) => update(s, { status: 'review', finishedAt: Date.now() }));
      },
      clear() {
        set({ session: null });
      },
    }),
    { name: 'aimlify-round-session', version: 1, storage: createJSONStorage(() => durableStorage) },
  ),
);
