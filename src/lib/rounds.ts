/**
 * Coding rounds (the coding judge) and interview loops: drawing problems and marking rounds.
 * Pure functions over the problem bank, so they are easy to test.
 */
import type { ExamQuestion } from '@/content/exams';
import type { Problem } from '@/content/types';
import { seededShuffle } from './util';

/** A slot draws one problem: from coding problems in these topics, or from AI-assisted problems. */
export type Slot = { topics: string[] } | { assisted: true };

export interface RoundFormat {
  id: string;
  title: string;
  blurb: string;
  minutes: number;
  slots: Slot[];
}

export const ROUND_FORMATS: RoundFormat[] = [
  {
    id: 'algorithms',
    title: 'Algorithms',
    blurb: 'Two classic coding-interview problems: arrays, hashing, graphs, dynamic programming. The round most ML and infrastructure loops still open with.',
    minutes: 45,
    slots: [{ topics: ['algorithms'] }, { topics: ['algorithms'] }],
  },
  {
    id: 'ml',
    title: 'ML coding',
    blurb: 'Implement ML from scratch under time pressure: a metric, a layer, an optimiser step or an algorithm, checked by hidden tests.',
    minutes: 45,
    slots: [{ topics: ['coding'] }, { topics: ['coding'] }],
  },
  {
    id: 'assisted',
    title: 'AI-assisted',
    blurb: 'An assistant has already written the code, and it is subtly wrong. Read critically, test edge cases and fix it: the new round some companies run with AI tools allowed.',
    minutes: 40,
    slots: [{ assisted: true }, { assisted: true }],
  },
  {
    id: 'mixed',
    title: 'Mixed',
    blurb: 'One algorithms problem and one ML implementation: a typical ML-engineer phone screen.',
    minutes: 45,
    slots: [{ topics: ['algorithms'] }, { topics: ['coding'] }],
  },
];

export const roundFormatById: Record<string, RoundFormat> = Object.fromEntries(ROUND_FORMATS.map((f) => [f.id, f]));

/** Problems that can fill a slot. Assisted problems only fill assisted slots. */
export function slotPool(slot: Slot, problems: Problem[]): Problem[] {
  return problems.filter((p) => p.kind === 'code' && p.exercise && ('assisted' in slot ? p.assisted : !p.assisted && slot.topics.includes(p.topic)));
}

/** One problem per slot: unseen first (in a seeded shuffle), never the same problem twice. */
export function drawSlots(slots: Slot[], problems: Problem[], seen: Set<string>, seed: string): string[] {
  const picked: string[] = [];
  slots.forEach((slot, i) => {
    const pool = slotPool(slot, problems).filter((p) => !picked.includes(p.id));
    const fresh = seededShuffle(pool.filter((p) => !seen.has(p.id)), `${seed}:${i}:fresh`);
    const old = seededShuffle(pool.filter((p) => seen.has(p.id)), `${seed}:${i}:seen`);
    const choice = [...fresh, ...old][0];
    if (choice) picked.push(choice.id);
  });
  return picked;
}

/** Choice and numeric problems become exam-style questions (the worked solution is the explanation). */
export function problemAsQuestion(p: Problem): ExamQuestion {
  return {
    id: p.id,
    prompt: p.prompt,
    kind: p.kind === 'numeric' ? 'numeric' : 'single',
    choices: p.choices,
    answer: p.answer,
    answerText: p.answerText,
    tolerance: p.tolerance,
    explanation: p.solution,
    topicId: p.topic,
  };
}

export function gradableIn(topics: string[], problems: Problem[]): Problem[] {
  return problems.filter((p) => topics.includes(p.topic) && (p.kind === 'choice' || p.kind === 'numeric'));
}

export function openIn(topics: string[], problems: Problem[]): Problem[] {
  return problems.filter((p) => topics.includes(p.topic) && p.kind === 'open');
}

/** `count` items from a pool, unseen first, in a seeded shuffle. */
export function drawFresh<T extends { id: string }>(pool: T[], count: number, seen: Set<string>, seed: string): T[] {
  const fresh = seededShuffle(pool.filter((p) => !seen.has(p.id)), `${seed}:fresh`);
  const old = seededShuffle(pool.filter((p) => seen.has(p.id)), `${seed}:seen`);
  return [...fresh, ...old].slice(0, count);
}

/** Overall loop score: the plain average of the round percentages. */
export function loopScore(roundScores: number[]): number {
  return roundScores.length ? Math.round(roundScores.reduce((a, b) => a + b, 0) / roundScores.length) : 0;
}

/** How a loop went, in honest practice terms (never a hiring prediction). */
export function loopSignal(score: number): { label: string; tone: 'good' | 'warn' | 'bad'; blurb: string } {
  if (score >= 80) return { label: 'Strong practice loop', tone: 'good', blurb: 'Every round held up. Keep the habit: run a loop a week and vary the role.' };
  if (score >= 60) return { label: 'Promising, with gaps', tone: 'warn', blurb: 'Most rounds went well. Drill the weakest round below before your next loop.' };
  return { label: 'Keep practising', tone: 'bad', blurb: 'Interview loops are a skill of their own. Work on the lessons linked below, then try again.' };
}
