import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import type { ExamAnswer } from '@/lib/exams';
import { durableStorage } from '@/lib/platform';

/** One round of a loop in progress. Problems and prompts are drawn when the loop starts. */
export interface LoopRoundState {
  /** Set when the round begins (rounds start one after another). */
  startedAt: number | null;
  deadline: number | null;
  /** work: the clock runs; grade: self-grading against the rubric; done: scored. */
  phase: 'work' | 'grade' | 'done';
  problemIds: string[];
  promptIds: string[];
  /** Code drafts, or written answers and outlines, by problem or prompt id. */
  drafts: Record<string, string>;
  passed: Record<string, boolean>;
  answers: Record<string, ExamAnswer>;
  /** Rubric items ticked, by problem or prompt id. */
  checked: Record<string, number[]>;
  score?: number;
}

export interface LoopSession {
  role: string;
  status: 'active' | 'report';
  startedAt: number;
  current: number;
  rounds: LoopRoundState[];
  recorded?: boolean;
}

interface LoopSessionState {
  session: LoopSession | null;
  start(role: string, rounds: Array<Pick<LoopRoundState, 'problemIds' | 'promptIds'>>, firstMinutes: number): void;
  patchRound(index: number, patch: Partial<LoopRoundState>): void;
  setDraft(index: number, id: string, text: string): void;
  setAnswer(index: number, id: string, answer: ExamAnswer): void;
  setPassed(index: number, id: string, ok: boolean): void;
  toggleCheck(index: number, id: string, item: number): void;
  /** Score the current round and start the next one (or open the report after the last). */
  advance(score: number, nextMinutes: number | null): void;
  markRecorded(): void;
  clear(): void;
}

function withRound(s: LoopSessionState, index: number, fn: (r: LoopRoundState) => LoopRoundState) {
  if (!s.session) return {};
  const rounds = s.session.rounds.map((r, i) => (i === index ? fn(r) : r));
  return { session: { ...s.session, rounds } };
}

export const useLoopSession = create<LoopSessionState>()(
  persist(
    (set) => ({
      session: null,
      start(role, rounds, firstMinutes) {
        const now = Date.now();
        set({
          session: {
            role,
            status: 'active',
            startedAt: now,
            current: 0,
            rounds: rounds.map((r, i) => ({
              ...r,
              startedAt: i === 0 ? now : null,
              deadline: i === 0 ? now + firstMinutes * 60_000 : null,
              phase: 'work',
              drafts: {},
              passed: {},
              answers: {},
              checked: {},
            })),
          },
        });
      },
      patchRound(index, patch) {
        set((s) => withRound(s, index, (r) => ({ ...r, ...patch })));
      },
      setDraft(index, id, text) {
        set((s) => withRound(s, index, (r) => ({ ...r, drafts: { ...r.drafts, [id]: text } })));
      },
      setAnswer(index, id, answer) {
        set((s) => withRound(s, index, (r) => ({ ...r, answers: { ...r.answers, [id]: answer } })));
      },
      setPassed(index, id, ok) {
        // Once a problem has passed, a later failing run doesn't take it away.
        set((s) => withRound(s, index, (r) => ({ ...r, passed: { ...r.passed, [id]: Boolean(r.passed[id]) || ok } })));
      },
      toggleCheck(index, id, item) {
        set((s) =>
          withRound(s, index, (r) => {
            const cur = r.checked[id] ?? [];
            return { ...r, checked: { ...r.checked, [id]: cur.includes(item) ? cur.filter((x) => x !== item) : [...cur, item] } };
          }),
        );
      },
      advance(score, nextMinutes) {
        set((s) => {
          if (!s.session) return {};
          const i = s.session.current;
          const now = Date.now();
          const rounds = s.session.rounds.map((r, k) => {
            if (k === i) return { ...r, phase: 'done' as const, score };
            if (k === i + 1 && nextMinutes !== null) return { ...r, startedAt: now, deadline: now + nextMinutes * 60_000 };
            return r;
          });
          const last = i + 1 >= rounds.length;
          return { session: { ...s.session, rounds, current: last ? i : i + 1, status: last ? 'report' : 'active' } };
        });
      },
      markRecorded() {
        set((s) => (s.session ? { session: { ...s.session, recorded: true } } : {}));
      },
      clear() {
        set({ session: null });
      },
    }),
    { name: 'aimlify-loop-session', version: 1, storage: createJSONStorage(() => durableStorage) },
  ),
);
