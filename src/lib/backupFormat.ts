/**
 * The backup file: what "Export progress" writes and "Import progress" reads.
 *
 * Files come from any version of the app since 0.1.0, and may have been edited or damaged on the way. Every
 * record is checked, so a bad one is left out instead of breaking a page later.
 */
import { initialData, withLedger, type Ledger } from '@/store/initial';
import type { ExamAttempt, ExamRecord, LoopResult, NapkinResult, ProgressData, ProjectRecord, RoundResult } from '@/store/progress';
import type { ProjectWork } from '@/store/workspace';

export interface Backup {
  /** When the file was written, or '' if it doesn't say. */
  exportedAt: string;
  /** Complete progress, without a device name: that belongs to the device that wrote the file. */
  progress: ProgressData;
  work: Record<string, ProjectWork>;
  /** Code typed into exercises (0.6.0). */
  drafts: Record<string, string>;
}

export function writeBackup(progress: ProgressData, work: Record<string, ProjectWork>, drafts: Record<string, string>, now = new Date()): string {
  const data: Record<string, unknown> = {};
  for (const key of Object.keys(initialData()) as (keyof ProgressData)[]) if (key !== 'device') data[key] = progress[key];
  // Names used by files since 0.2.0: project code sits next to the progress.
  data.projectWork = work;
  data.drafts = drafts;
  return JSON.stringify({ app: 'aimlify', exportedAt: now.toISOString(), data }, null, 2);
}

/* ------------------------------ Checked reading ------------------------------ */

type Raw = Record<string, unknown>;
const isRaw = (v: unknown): v is Raw => typeof v === 'object' && v !== null && !Array.isArray(v);
const raw = (v: unknown): Raw => (isRaw(v) ? v : {});
const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
/** Counts, scores and XP are never negative. */
const count = (v: unknown): number => Math.max(0, num(v));
const text = (v: unknown): string => (typeof v === 'string' ? v : '');
/** A date and time in the form the app writes, which can be compared as text, or '' if nobody can read it. */
const date = (v: unknown): string => {
  const ms = typeof v === 'string' ? Date.parse(v) : NaN;
  return Number.isNaN(ms) ? '' : new Date(ms).toISOString();
};
const bool = (v: unknown, fallback: boolean): boolean => (typeof v === 'boolean' ? v : fallback);
const oneOf = <T extends string>(v: unknown, options: readonly T[], fallback: T): T => (options.includes(v as T) ? (v as T) : fallback);

/** Entries of an object, each read by `read`; entries it rejects (null) are dropped. */
function entries<T>(v: unknown, read: (value: unknown, key: string) => T | null): Record<string, T> {
  return Object.fromEntries(
    Object.entries(raw(v)).flatMap(([key, value]) => {
      const out = key === '__proto__' ? null : read(value, key);
      return out === null ? [] : [[key, out] as const];
    }),
  );
}
const records = <T>(v: unknown, read: (r: Raw) => T | null) => entries(v, (x) => (isRaw(x) ? read(x) : null));
const strings = (v: unknown) => entries(v, (x) => (typeof x === 'string' ? x : null));
const dates = (v: unknown) => entries(v, (x) => date(x) || null);
const counts = (v: unknown) => entries(v, (x) => (typeof x === 'number' && Number.isFinite(x) && x >= 0 ? x : null));
/** A list of dated results. */
const list = <T>(v: unknown, read: (r: Raw, at: string) => T): T[] => (Array.isArray(v) ? v.filter((x): x is Raw => isRaw(x) && date(x.at) !== '').map((x) => read(x, date(x.at))) : []);
const ids = (v: unknown): string[] => (Array.isArray(v) ? [...new Set(v.filter((x): x is string => typeof x === 'string'))] : []);
/** `{ [key]: value }`, or nothing when there's no value. */
const optional = <K extends string>(key: K, v: unknown) => (typeof v === 'string' && v ? ({ [key]: v } as Record<K, string>) : {});

const DAY = /^\d{4}-\d{2}-\d{2}$/;

function readLedger(v: unknown): Ledger {
  return entries(v, (days) => (isRaw(days) ? counts(days) : null));
}

function readExam(r: Raw): ExamRecord {
  const attempts = list(r.attempts, (a, at): ExamAttempt => ({
    at,
    score: count(a.score),
    points: count(a.points),
    total: count(a.total),
    passed: bool(a.passed, false),
    seconds: count(a.seconds),
    byTopic: entries(a.byTopic, (t) => (Array.isArray(t) && t.length === 2 ? ([count(t[0]), count(t[1])] as [number, number]) : null)),
  }));
  return { attempts, best: count(r.best), ...optional('passedAt', date(r.passedAt)), seen: ids(r.seen) };
}

/** Progress from a backup or an earlier save, complete and safe to use. */
export function readProgress(value: unknown): ProgressData {
  const base = initialData();
  const d = raw(value);
  const profile = raw(d.profile);
  const settings = raw(d.settings);
  const napkin = raw(d.napkin);
  const doctor = raw(d.doctor);
  const mock = raw(d.mock);
  const gauntlet = raw(raw(d.drills).gauntlet);
  const shapes = raw(raw(d.drills).shapes);
  const rounds = raw(d.rounds);
  const streak = raw(d.streak);
  const placement = isRaw(d.placement) ? d.placement : null;
  return withLedger({
    schema: 1,
    profile: {
      name: text(profile.name).slice(0, 32),
      avatar: text(profile.avatar).slice(0, 16) || base.profile.avatar,
      experience: oneOf(profile.experience, ['new', 'some', 'strong', 'pro'], base.profile.experience),
      role: oneOf(profile.role, ['ml-engineer', 'ai-engineer', 'infra', 'researcher', 'data-scientist', 'curious'], base.profile.role),
      dailyGoal: Math.min(1000, count(profile.dailyGoal)) || base.profile.dailyGoal,
      onboarded: bool(profile.onboarded, false),
      createdAt: date(profile.createdAt) || base.profile.createdAt,
    },
    xp: count(d.xp),
    dailyXp: Object.fromEntries(Object.entries(counts(d.dailyXp)).filter(([day]) => DAY.test(day))),
    ledger: readLedger(d.ledger),
    device: '',
    lessons: records(d.lessons, (r) => (date(r.completedAt) ? { completedAt: date(r.completedAt), score: count(r.score), total: count(r.total) } : null)),
    quiz: records(d.quiz, (r) => ({ correct: bool(r.correct, false), firstTry: bool(r.firstTry, false), attempts: count(r.attempts), ...(r.revealed === true && { revealed: true }) })),
    problems: records(d.problems, (r) => ({
      status: oneOf(r.status, ['solved', 'attempted', 'revealed'], 'attempted'),
      attempts: count(r.attempts),
      hints: count(r.hints),
      ...optional('solvedAt', date(r.solvedAt)),
      ...(typeof r.xp === 'number' && { xp: count(r.xp) }),
    })),
    exercises: dates(d.exercises),
    cards: records(d.cards, (r) => (DAY.test(text(r.due)) ? { box: Math.min(6, Math.round(count(r.box))), due: text(r.due), reviews: count(r.reviews), lapses: count(r.lapses) } : null)),
    cardReviews: count(d.cardReviews),
    labs: dates(d.labs),
    achievements: dates(d.achievements),
    napkin: {
      best: entries(napkin.best, (x) => (typeof x === 'number' && Number.isFinite(x) ? x : null)),
      history: list(napkin.history, (r, at): NapkinResult => ({ at, mode: text(r.mode), score: num(r.score), correct: count(r.correct), wrong: count(r.wrong) })),
    },
    doctor: { games: count(doctor.games), best: count(doctor.best), perfect: count(doctor.perfect) },
    mock: {
      sessions: count(mock.sessions),
      best: count(mock.best),
      history: list(mock.history, (r, at) => ({ at, score: count(r.score), total: count(r.total), ...optional('role', r.role) })),
    },
    projects: records(d.projects, (r): ProjectRecord => ({
      steps: dates(r.steps),
      hints: counts(r.hints),
      startedAt: date(r.startedAt) || base.profile.createdAt,
      ...optional('completedAt', date(r.completedAt)),
      ...optional('exportedAt', date(r.exportedAt)),
    })),
    exams: records(d.exams, readExam),
    drills: {
      gauntlet: { games: count(gauntlet.games), best: count(gauntlet.best), bestStreak: count(gauntlet.bestStreak) },
      shapes: { games: count(shapes.games), best: count(shapes.best) },
    },
    notes: records(d.notes, (r) => (text(r.text).trim() ? { text: text(r.text), updatedAt: date(r.updatedAt) } : null)),
    placement:
      placement && date(placement.at)
        ? { at: date(placement.at), correct: count(placement.correct), total: count(placement.total), band: count(placement.band), startModule: text(placement.startModule) }
        : null,
    rounds: {
      history: list(rounds.history, (r, at): RoundResult => ({ at, format: text(r.format), solved: count(r.solved), total: count(r.total), seconds: count(r.seconds) })),
      seen: ids(rounds.seen),
    },
    loops: {
      history: list(raw(d.loops).history, (r, at): LoopResult => ({
        at,
        role: text(r.role),
        score: count(r.score),
        rounds: Array.isArray(r.rounds) ? r.rounds.filter(isRaw).map((x) => ({ kind: text(x.kind), title: text(x.title), score: count(x.score) })) : [],
      })),
    },
    streak: { current: count(streak.current), best: count(streak.best), lastDate: DAY.test(text(streak.lastDate)) ? text(streak.lastDate) : null },
    lastLessonId: text(d.lastLessonId) || null,
    lastSeenVersion: text(d.lastSeenVersion) || null,
    settings: {
      theme: oneOf(settings.theme, ['dark', 'light', 'system'], base.settings.theme),
      sound: bool(settings.sound, base.settings.sound),
      reduceMotion: bool(settings.reduceMotion, base.settings.reduceMotion),
      confetti: bool(settings.confetti, base.settings.confetti),
      reminders: bool(settings.reminders, base.settings.reminders),
      reminderTime: /^([01]\d|2[0-3]):[0-5]\d$/.test(text(settings.reminderTime)) ? text(settings.reminderTime) : base.settings.reminderTime,
      reminderAsked: bool(settings.reminderAsked, base.settings.reminderAsked),
    },
  });
}

/** The contents of a backup file, or null if it isn't one. */
export function readBackup(json: string): Backup | null {
  let file: unknown;
  try {
    // Some editors and mail programs put an invisible byte-order mark first.
    file = JSON.parse(json.replace(/^\uFEFF/, ''));
  } catch {
    return null;
  }
  if (!isRaw(file) || file.app !== 'aimlify' || !isRaw(file.data) || typeof file.data.xp !== 'number') return null;
  return {
    exportedAt: date(file.exportedAt),
    progress: readProgress(file.data),
    work: records(file.data.projectWork, (r) => ({ files: strings(r.files), writeup: strings(r.writeup), results: strings(r.results), updatedAt: date(r.updatedAt) })),
    drafts: strings(file.data.drafts),
  };
}
