/**
 * Combining progress from two devices: everything done on either one counts, once.
 *
 * Learning records come out the same whichever copy is "here" and however often the same file is imported.
 * XP is kept per device and per day (`ledger`), so combining takes the larger amount for each device and day:
 * the same day in both copies is the same XP seen twice, not twice the XP.
 */
import { ledgerTotals, type Ledger } from '@/store/initial';
import type { CardRecord, ExamRecord, LessonRecord, NoteRecord, ProblemRecord, ProgressData, ProjectRecord, QuizRecord } from '@/store/progress';
import type { ProjectWork } from '@/store/workspace';
import { addDays } from './util';

type Dict<T> = Record<string, T>;

const first = (a: string, b: string) => (a <= b ? a : b);
const last = (a: string, b: string) => (a >= b ? a : b);
const larger = (a: number, b: number) => Math.max(a, b);
const firstOf = (a?: string, b?: string) => (a && b ? first(a, b) : a || b || undefined);
const lastOf = (a?: string, b?: string) => (a && b ? last(a, b) : a || b || undefined);

const has = (o: object, key: string) => Object.prototype.hasOwnProperty.call(o, key);

/** Everything in either; `pick` decides where both have an entry. */
function union<T>(a: Dict<T>, b: Dict<T>, pick: (x: T, y: T, key: string) => T): Dict<T> {
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])];
  return Object.fromEntries(keys.map((k) => [k, has(a, k) && has(b, k) ? pick(a[k], b[k], k) : has(a, k) ? a[k] : b[k]]));
}

/** Two lists of dated results as one, oldest first, without repeats. */
function history<T extends { at: string }>(a: T[], b: T[], keep: number): T[] {
  const seen = new Map<string, T>();
  for (const x of [...a, ...b]) seen.set(x.at, seen.get(x.at) ?? x);
  return [...seen.values()].sort((x, y) => (x.at < y.at ? -1 : 1)).slice(-keep);
}

/* ------------------------------ One record at a time ------------------------------ */

/** The better score; if that's a tie, the one out of more questions. */
function lesson(a: LessonRecord, b: LessonRecord): LessonRecord {
  const share = (l: LessonRecord) => l.score / Math.max(1, l.total);
  const better = share(a) !== share(b) ? share(a) > share(b) : a.total >= b.total;
  return { ...(better ? a : b), completedAt: first(a.completedAt, b.completedAt) };
}

/** Right on the first try, then right, then answer shown, then still wrong. */
const quizRank = (q: QuizRecord) => (q.correct ? (q.firstTry ? 3 : 2) : q.revealed ? 1 : 0);
function quiz(a: QuizRecord, b: QuizRecord): QuizRecord {
  if (quizRank(a) !== quizRank(b)) return quizRank(a) > quizRank(b) ? a : b;
  return a.attempts >= b.attempts ? a : b;
}

const problemRank = { solved: 2, revealed: 1, attempted: 0 } as const;
function problem(a: ProblemRecord, b: ProblemRecord): ProblemRecord {
  if (a.status !== b.status) return problemRank[a.status] > problemRank[b.status] ? a : b;
  if (a.status !== 'solved') return { ...a, attempts: Math.max(a.attempts, b.attempts), hints: Math.max(a.hints, b.hints) };
  if ((a.xp ?? 0) !== (b.xp ?? 0)) return (a.xp ?? 0) > (b.xp ?? 0) ? a : b;
  return (a.solvedAt ?? '') <= (b.solvedAt ?? '') ? a : b;
}

/** The copy that was reviewed more; if that's a tie, the one that's due sooner (an extra review does no harm). */
function card(a: CardRecord, b: CardRecord): CardRecord {
  if (a.reviews !== b.reviews) return a.reviews > b.reviews ? a : b;
  if (a.due !== b.due) return a.due < b.due ? a : b;
  if (a.box !== b.box) return a.box < b.box ? a : b;
  return a.lapses >= b.lapses ? a : b;
}

/** A note written differently on two devices keeps both texts, the newer one first. */
function note(a: NoteRecord, b: NoteRecord): NoteRecord {
  const updatedAt = last(a.updatedAt, b.updatedAt);
  if (a.text.includes(b.text.trim())) return { text: a.text, updatedAt };
  if (b.text.includes(a.text.trim())) return { text: b.text, updatedAt };
  const aFirst = a.updatedAt !== b.updatedAt ? a.updatedAt > b.updatedAt : a.text < b.text;
  const [newer, older] = aFirst ? [a, b] : [b, a];
  return { text: `${newer.text.trimEnd()}\n\n---\n\n${older.text.trimStart()}`, updatedAt };
}

function project(a: ProjectRecord, b: ProjectRecord): ProjectRecord {
  const completedAt = firstOf(a.completedAt, b.completedAt);
  const exportedAt = lastOf(a.exportedAt, b.exportedAt);
  return {
    steps: union(a.steps, b.steps, first),
    hints: union(a.hints, b.hints, larger),
    startedAt: first(a.startedAt, b.startedAt),
    ...(completedAt && { completedAt }),
    ...(exportedAt && { exportedAt }),
  };
}

function exam(a: ExamRecord, b: ExamRecord): ExamRecord {
  const passedAt = firstOf(a.passedAt, b.passedAt);
  return { attempts: history(a.attempts, b.attempts, 20), best: Math.max(a.best, b.best), ...(passedAt && { passedAt }), seen: [...new Set([...a.seen, ...b.seen])] };
}

/** The streak that the combined days add up to. */
function streak(dailyXp: Dict<number>, a: ProgressData['streak'], b: ProgressData['streak']): ProgressData['streak'] {
  let run = 0;
  let best = Math.max(a.best, b.best);
  let day = '';
  for (const d of Object.keys(dailyXp).filter((k) => dailyXp[k] > 0).sort()) {
    run = day && addDays(day, 1) === d ? run + 1 : 1;
    best = Math.max(best, run);
    day = d;
  }
  const lastDate = [day, a.lastDate ?? '', b.lastDate ?? ''].sort().at(-1) || null;
  if (!lastDate) return { current: 0, best, lastDate };
  const current = Math.max(day === lastDate ? run : 0, a.lastDate === lastDate ? a.current : 0, b.lastDate === lastDate ? b.current : 0);
  return { current, best: Math.max(best, current), lastDate };
}

/* ------------------------------ Whole copies ------------------------------ */

/**
 * `here` combined with a copy from another device. The name, settings and place in the app stay as they are
 * here. Both copies need a complete ledger (`withLedger`).
 */
export function combineProgress(here: ProgressData, other: ProgressData): ProgressData {
  const ledger: Ledger = union(here.ledger, other.ledger, (a, b) => union(a, b, larger));
  const totals = ledgerTotals(ledger);
  const cards = union(here.cards, other.cards, card);
  const mocks = history(here.mock.history, other.mock.history, 50);
  const { gauntlet, shapes } = here.drills;
  const placements = [here.placement, other.placement].filter((p) => p !== null).sort((x, y) => (x.at < y.at ? -1 : 1));
  return {
    ...here,
    profile: { ...here.profile, createdAt: first(here.profile.createdAt, other.profile.createdAt) },
    ...totals,
    ledger,
    lessons: union(here.lessons, other.lessons, lesson),
    quiz: union(here.quiz, other.quiz, quiz),
    problems: union(here.problems, other.problems, problem),
    exercises: union(here.exercises, other.exercises, first),
    cards,
    cardReviews: Math.max(here.cardReviews, other.cardReviews, Object.values(cards).reduce((n, c) => n + c.reviews, 0)),
    labs: union(here.labs, other.labs, first),
    achievements: union(here.achievements, other.achievements, first),
    napkin: { best: union(here.napkin.best, other.napkin.best, larger), history: history(here.napkin.history, other.napkin.history, 100) },
    doctor: {
      games: Math.max(here.doctor.games, other.doctor.games),
      best: Math.max(here.doctor.best, other.doctor.best),
      perfect: Math.max(here.doctor.perfect, other.doctor.perfect),
    },
    mock: { sessions: Math.max(here.mock.sessions, other.mock.sessions, mocks.length), best: Math.max(here.mock.best, other.mock.best), history: mocks },
    projects: union(here.projects, other.projects, project),
    exams: union(here.exams, other.exams, exam),
    drills: {
      gauntlet: {
        games: Math.max(gauntlet.games, other.drills.gauntlet.games),
        best: Math.max(gauntlet.best, other.drills.gauntlet.best),
        bestStreak: Math.max(gauntlet.bestStreak, other.drills.gauntlet.bestStreak),
      },
      shapes: { games: Math.max(shapes.games, other.drills.shapes.games), best: Math.max(shapes.best, other.drills.shapes.best) },
    },
    notes: union(here.notes, other.notes, note),
    placement: placements.at(-1) ?? null,
    rounds: { history: history(here.rounds.history, other.rounds.history, 50), seen: [...new Set([...here.rounds.seen, ...other.rounds.seen])] },
    loops: { history: history(here.loops.history, other.loops.history, 30) },
    streak: streak(totals.dailyXp, here.streak, other.streak),
    lastLessonId: here.lastLessonId ?? other.lastLessonId,
  };
}

/** What's needed to choose between two versions of a project file. */
export interface FileFacts {
  /** The text the file starts with, before the learner changes it. */
  starter(projectId: string, path: string): string | undefined;
  /** How many of the steps that use this file have passed, here and in the other copy. */
  passed(projectId: string, path: string): { here: number; other: number };
}

/**
 * Project code and write-ups from two devices. Where both have a file, the version that passes more steps
 * wins, then one that was changed over one that wasn't, then the newer one.
 */
export function combineWork(here: Dict<ProjectWork>, other: Dict<ProjectWork>, facts: FileFacts): Dict<ProjectWork> {
  return union(here, other, (a, b, projectId) => {
    const newest = <T>(x: T, y: T) => (a.updatedAt >= b.updatedAt ? x : y);
    return {
      files: union(a.files, b.files, (x, y, path) => {
        if (x === y) return x;
        const passed = facts.passed(projectId, path);
        if (passed.here !== passed.other) return passed.here > passed.other ? x : y;
        const starter = facts.starter(projectId, path);
        if (x === starter) return y;
        if (y === starter) return x;
        return newest(x, y);
      }),
      writeup: union(a.writeup, b.writeup, (x, y) => (!x.trim() ? y : !y.trim() ? x : newest(x, y))),
      results: union(a.results, b.results, newest),
      updatedAt: last(a.updatedAt, b.updatedAt),
    };
  });
}

/** Code typed into exercises. It carries no dates, so this device's version stays unless only the other one passed. */
export function combineDrafts(here: Dict<string>, other: Dict<string>, passed: { here: Dict<unknown>; other: Dict<unknown> }): Dict<string> {
  return union(here, other, (a, b, id) => (passed.other[id] && !passed.here[id] ? b : a));
}
