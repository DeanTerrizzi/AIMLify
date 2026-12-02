import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import { durableStorage } from '@/lib/platform';
import type { ExamAnswer, ExamMark } from '@/lib/exams';

/**
 * The exam being taken (or just finished). Persisted so closing the window doesn't lose an attempt;
 * the clock keeps running from `startedAt`, as in a real exam.
 */
export interface ExamSession {
  trackId: string;
  status: 'active' | 'review';
  startedAt: number;
  deadline: number;
  questionIds: string[];
  codingIds: string[];
  answers: Record<string, ExamAnswer>;
  flagged: string[];
  codeDrafts: Record<string, string>;
  codePassed: Record<string, boolean>;
  current: number;
  /** Set when the exam is submitted. */
  mark?: ExamMark;
  finishedAt?: number;
}

interface ExamSessionState {
  session: ExamSession | null;
  start(trackId: string, questionIds: string[], codingIds: string[], minutes: number): void;
  answer(questionId: string, answer: ExamAnswer): void;
  toggleFlag(questionId: string): void;
  go(index: number): void;
  setDraft(codingId: string, code: string): void;
  passCode(codingId: string, passed: boolean): void;
  finish(mark: ExamMark): void;
  clear(): void;
}

const update = (s: ExamSessionState, patch: Partial<ExamSession>) => (s.session ? { session: { ...s.session, ...patch } } : {});

export const useExamSession = create<ExamSessionState>()(
  persist(
    (set) => ({
      session: null,
      start(trackId, questionIds, codingIds, minutes) {
        const now = Date.now();
        set({
          session: { trackId, status: 'active', startedAt: now, deadline: now + minutes * 60_000, questionIds, codingIds, answers: {}, flagged: [], codeDrafts: {}, codePassed: {}, current: 0 },
        });
      },
      answer(questionId, answer) {
        set((s) => update(s, { answers: { ...s.session?.answers, [questionId]: answer } }));
      },
      toggleFlag(questionId) {
        set((s) => {
          const flagged = s.session?.flagged ?? [];
          return update(s, { flagged: flagged.includes(questionId) ? flagged.filter((x) => x !== questionId) : [...flagged, questionId] });
        });
      },
      go(index) {
        set((s) => update(s, { current: index }));
      },
      setDraft(codingId, code) {
        set((s) => update(s, { codeDrafts: { ...s.session?.codeDrafts, [codingId]: code } }));
      },
      passCode(codingId, passed) {
        // Once a coding task has passed its tests, a later failing run doesn't take the points away.
        set((s) => update(s, { codePassed: { ...s.session?.codePassed, [codingId]: Boolean(s.session?.codePassed[codingId]) || passed } }));
      },
      finish(mark) {
        set((s) => update(s, { status: 'review', mark, finishedAt: Date.now() }));
      },
      clear() {
        set({ session: null });
      },
    }),
    { name: 'aimlify-exam-session', version: 1, storage: createJSONStorage(() => durableStorage) },
  ),
);
