/** Drawing exam papers and marking them. Pure functions, so they are easy to test. */
import type { ExamDef, ExamQuestion } from '@/content/exams';
import type { CodeExercise } from '@/content/types';
import { DEFAULT_TOLERANCE, isClose, tryEvaluate } from './expr';
import { seededShuffle } from './util';

export interface ExamPaper {
  questions: ExamQuestion[];
  coding: CodeExercise[];
}

/** A response to one question: chosen choice indices (into q.choices) or a numeric answer as typed. */
export interface ExamAnswer {
  selected?: number[];
  numeric?: string;
}

/**
 * Split `count` questions across topics in proportion to their pool sizes (largest remainders get the
 * spare places), giving every topic at least one question when there are enough to go round.
 */
export function allocate(poolSizes: number[], count: number): number[] {
  const total = poolSizes.reduce((a, b) => a + b, 0);
  if (!total) return poolSizes.map(() => 0);
  count = Math.min(count, total);
  const exact = poolSizes.map((n) => (n / total) * count);
  const alloc = exact.map((x, i) => Math.min(poolSizes[i], Math.floor(x)));
  if (count >= poolSizes.filter((n) => n > 0).length) {
    poolSizes.forEach((n, i) => {
      if (n > 0 && alloc[i] === 0) alloc[i] = 1;
    });
  }
  let left = count - alloc.reduce((a, b) => a + b, 0);
  const order = exact.map((_, i) => i).sort((a, b) => exact[b] - Math.floor(exact[b]) - (exact[a] - Math.floor(exact[a])) || a - b);
  while (left > 0) {
    let placed = false;
    for (const i of order) {
      if (left > 0 && alloc[i] < poolSizes[i]) {
        alloc[i]++;
        left--;
        placed = true;
      }
    }
    if (!placed) break;
  }
  while (left < 0) {
    // Minimum-one rounding overshot: take back from the largest allocations.
    const i = alloc.indexOf(Math.max(...alloc));
    alloc[i]--;
    left++;
  }
  return alloc;
}

/** Unseen items first (in a seeded shuffle), then seen ones, so retakes bring fresh questions. */
function freshFirst<T extends { id: string }>(items: T[], seen: Set<string>, key: string): T[] {
  const fresh = seededShuffle(items.filter((x) => !seen.has(x.id)), `${key}:fresh`);
  const old = seededShuffle(items.filter((x) => seen.has(x.id)), `${key}:seen`);
  return [...fresh, ...old];
}

export function buildPaper(exam: ExamDef, seen: Set<string>, seed: string): ExamPaper {
  const alloc = allocate(
    exam.topics.map((t) => t.questions.length),
    exam.questionCount,
  );
  const picked = exam.topics.flatMap((t, i) => freshFirst(t.questions, seen, `${seed}:${t.id}`).slice(0, alloc[i]));
  return {
    questions: seededShuffle(picked, `${seed}:order`),
    coding: freshFirst(exam.coding, seen, `${seed}:code`).slice(0, exam.codingCount),
  };
}

export function isAnswerCorrect(q: ExamQuestion, a: ExamAnswer | undefined): boolean {
  if (!a) return false;
  if (q.kind === 'numeric') {
    const v = tryEvaluate(a.numeric ?? '');
    return v !== null && isClose(v, q.answer ?? NaN, q.tolerance ?? DEFAULT_TOLERANCE);
  }
  const want = q.choices.map((c, i) => (c.correct ? i : -1)).filter((i) => i >= 0);
  const got = a.selected ?? [];
  return want.length === got.length && want.every((i) => got.includes(i));
}

export function isAnswered(q: ExamQuestion, a: ExamAnswer | undefined): boolean {
  return q.kind === 'numeric' ? tryEvaluate(a?.numeric ?? '') !== null : Boolean(a?.selected?.length);
}

export interface ExamMark {
  points: number;
  total: number;
  /** Percentage, rounded to a whole number. */
  score: number;
  passed: boolean;
  /** Topic id → [points earned, points available]; coding tasks are under "coding". */
  byTopic: Record<string, [number, number]>;
}

export function markPaper(exam: ExamDef, paper: ExamPaper, answers: Record<string, ExamAnswer>, codePassed: Record<string, boolean>): ExamMark {
  const byTopic: Record<string, [number, number]> = {};
  let points = 0;
  for (const q of paper.questions) {
    const right = isAnswerCorrect(q, answers[q.id]);
    const t = (byTopic[q.topicId] ??= [0, 0]);
    t[1] += 1;
    if (right) {
      t[0] += 1;
      points += 1;
    }
  }
  for (const c of paper.coding) {
    const t = (byTopic.coding ??= [0, 0]);
    t[1] += exam.codingPoints;
    if (codePassed[c.id]) {
      t[0] += exam.codingPoints;
      points += exam.codingPoints;
    }
  }
  const total = paper.questions.length + paper.coding.length * exam.codingPoints;
  const score = total ? Math.round((100 * points) / total) : 0;
  return { points, total, score, passed: score >= exam.passPercent, byTopic };
}
