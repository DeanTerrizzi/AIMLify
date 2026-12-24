import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import { durableStorage } from '@/lib/platform';
import { addDays, dayKey } from '@/lib/util';
import { levelFromXp } from '@/lib/levels';
import { lessonById, lessons, problemById } from '@/content';
import { useUI } from './ui';
import { ACHIEVEMENTS } from './achievements';
import { initialData, newDeviceId, UNDATED, withLedger, type Ledger } from './initial';

export type Experience = 'new' | 'some' | 'strong' | 'pro';
export type Role = 'ml-engineer' | 'ai-engineer' | 'infra' | 'researcher' | 'data-scientist' | 'curious';
export type CardGrade = 'again' | 'hard' | 'good' | 'easy';

export interface Profile {
  name: string;
  avatar: string;
  experience: Experience;
  role: Role;
  dailyGoal: number;
  onboarded: boolean;
  createdAt: string;
}

export interface Settings {
  theme: 'dark' | 'light' | 'system';
  sound: boolean;
  reduceMotion: boolean;
  confetti: boolean;
  /** Phone apps: reminders on days without any study yet, at `reminderTime` ("19:00") (0.6.0). */
  reminders: boolean;
  reminderTime: string;
  /** Home has offered reminders once. */
  reminderAsked: boolean;
}

export interface LessonRecord {
  completedAt: string;
  score: number;
  total: number;
}

export interface QuizRecord {
  correct: boolean;
  firstTry: boolean;
  attempts: number;
  revealed?: boolean;
}

export interface ProblemRecord {
  status: 'solved' | 'attempted' | 'revealed';
  attempts: number;
  hints: number;
  solvedAt?: string;
  xp?: number;
}

export interface CardRecord {
  box: number;
  due: string;
  reviews: number;
  lapses: number;
}

export interface NapkinResult {
  at: string;
  mode: string;
  score: number;
  correct: number;
  wrong: number;
}

export interface ProjectRecord {
  /** Step id → when its tests first passed. */
  steps: Record<string, string>;
  /** Step id → hints shown. */
  hints: Record<string, number>;
  startedAt: string;
  completedAt?: string;
  exportedAt?: string;
}

export interface ExamAttempt {
  at: string;
  /** Percentage of points, 0–100. */
  score: number;
  points: number;
  total: number;
  passed: boolean;
  seconds: number;
  /** Topic id → [points earned, points available]. */
  byTopic: Record<string, [number, number]>;
}

export interface ExamRecord {
  attempts: ExamAttempt[];
  best: number;
  passedAt?: string;
  /** Question ids already seen, so retakes draw fresh questions first. */
  seen: string[];
}

/** A learner's own note on a lesson (Markdown). */
export interface NoteRecord {
  text: string;
  updatedAt: string;
}

/** The placement quiz on the Path page: where it suggested starting. */
export interface PlacementResult {
  at: string;
  correct: number;
  total: number;
  /** Index of the first band the learner didn't pass (bands.length if they passed them all). */
  band: number;
  /** Module the quiz suggested starting with. */
  startModule: string;
}

/** A timed coding round (the coding judge). */
export interface RoundResult {
  at: string;
  format: string;
  solved: number;
  total: number;
  seconds: number;
}

/** A full interview loop: several timed rounds for one role. Scores are percentages. */
export interface LoopResult {
  at: string;
  role: string;
  score: number;
  rounds: { kind: string; title: string; score: number }[];
}

export interface ProgressData {
  schema: 1;
  profile: Profile;
  xp: number;
  dailyXp: Record<string, number>;
  /** The same XP by device and day, so progress from two devices can be combined without counting it twice (0.6.0). */
  ledger: Ledger;
  /** This installation's name in the ledger. Backups leave it out, so every device keeps its own. */
  device: string;
  lessons: Record<string, LessonRecord>;
  quiz: Record<string, QuizRecord>;
  problems: Record<string, ProblemRecord>;
  exercises: Record<string, string>;
  cards: Record<string, CardRecord>;
  cardReviews: number;
  labs: Record<string, string>;
  achievements: Record<string, string>;
  /** Napkin Math Sprint: best score per mode and recent sessions. */
  napkin: { best: Record<string, number>; history: NapkinResult[] };
  /** Training Run Doctor: games played, best score, and games with every diagnosis right. */
  doctor: { games: number; best: number; perfect: number };
  /** Mock interviews; `role` is recorded from 0.2.0 on (older sessions count as "mixed"). */
  mock: { sessions: number; best: number; history: { at: string; score: number; total: number; role?: string }[] };
  /** Portfolio projects: step completions, hints and milestones (the code itself lives in the workspace store). */
  projects: Record<string, ProjectRecord>;
  /** Track exams, by track id. */
  exams: Record<string, ExamRecord>;
  drills: { gauntlet: { games: number; best: number; bestStreak: number }; shapes: { games: number; best: number } };
  /** Lesson id → the learner's note (0.5.0). */
  notes: Record<string, NoteRecord>;
  /** The latest placement-quiz result (0.5.0). */
  placement: PlacementResult | null;
  /** Timed coding rounds; `seen` holds problem ids already drawn, so new rounds bring fresh problems (0.5.0). */
  rounds: { history: RoundResult[]; seen: string[] };
  /** Full interview loops (0.5.0). */
  loops: { history: LoopResult[] };
  streak: { current: number; best: number; lastDate: string | null };
  lastLessonId: string | null;
  lastSeenVersion: string | null;
  settings: Settings;
}

interface Actions {
  awardXp(amount: number, reason: string): void;
  completeOnboarding(profile: Omit<Profile, 'onboarded' | 'createdAt'>): void;
  updateProfile(patch: Partial<Profile>): void;
  setSettings(patch: Partial<Settings>): void;
  answerQuestion(id: string, correct: boolean): void;
  revealQuestion(id: string): void;
  completeLesson(id: string): boolean;
  setLastLesson(id: string): void;
  attemptProblem(id: string, correct: boolean): void;
  takeHint(id: string): void;
  revealProblem(id: string): void;
  selfGradeProblem(id: string, solved: boolean): void;
  passExercise(id: string): void;
  visitLab(id: string): void;
  reviewCard(id: string, grade: CardGrade): void;
  recordNapkin(r: Omit<NapkinResult, 'at'>): void;
  recordDoctor(score: number, total: number): void;
  recordMock(score: number, total: number, role?: string): void;
  startProject(id: string): void;
  passProjectStep(projectId: string, stepId: string, xp: number, title: string): void;
  takeProjectHint(projectId: string, stepId: string): void;
  completeProject(projectId: string, title: string): void;
  markProjectExported(projectId: string): void;
  recordExam(trackId: string, attempt: ExamAttempt, seen: string[]): void;
  recordGauntlet(score: number, bestStreak: number): void;
  recordShapes(correct: number): void;
  setNote(lessonId: string, text: string): void;
  recordPlacement(r: Omit<PlacementResult, 'at'>): void;
  recordRound(r: Omit<RoundResult, 'at'>, seen: string[]): void;
  recordLoop(r: Omit<LoopResult, 'at'>): void;
  markVersionSeen(version: string): void;
  checkAchievements(): void;
  /** After an import: records achievements it completes, quietly, and returns how many there were. */
  settleAchievements(): number;
  resetAll(): void;
}

export type ProgressState = ProgressData & Actions;

/** Leitner-style review intervals (days) for boxes 1..6. */
const CARD_INTERVALS = [1, 3, 7, 14, 30, 60];

export const useProgress = create<ProgressState>()(
  persist(
    (set, get) => ({
      ...initialData(),

      awardXp(amount, reason) {
        if (!(amount > 0)) return;
        const s = get();
        const today = dayKey();
        const before = s.dailyXp[today] ?? 0;
        const prevLevel = levelFromXp(s.xp);
        const xp = s.xp + amount;
        let streak = s.streak;
        let streakUp = false;
        if (streak.lastDate !== today) {
          const continued = streak.lastDate === addDays(today, -1);
          const current = continued ? streak.current + 1 : 1;
          streak = { current, best: Math.max(streak.best, current), lastDate: today };
          streakUp = continued;
        }
        const device = s.device || newDeviceId();
        const mine = s.ledger[device] ?? {};
        set({ xp, dailyXp: { ...s.dailyXp, [today]: before + amount }, ledger: { ...s.ledger, [device]: { ...mine, [today]: (mine[today] ?? 0) + amount } }, device, streak });
        const ui = useUI.getState();
        ui.pushToast({ kind: 'xp', title: `+${amount} XP`, body: reason, amount });
        if (streakUp && streak.current > 1) ui.pushToast({ kind: 'streak', title: `${streak.current}-day streak!`, body: 'Keep the flame alive 🔥' });
        if (before < s.profile.dailyGoal && before + amount >= s.profile.dailyGoal) {
          ui.pushToast({ kind: 'goal', title: 'Daily goal reached!', body: `You hit ${s.profile.dailyGoal} XP today. Nice work.` });
        }
        const level = levelFromXp(xp);
        if (level > prevLevel) ui.showLevelUp(level);
        get().checkAchievements();
      },

      completeOnboarding(profile) {
        set({ profile: { ...profile, onboarded: true, createdAt: new Date().toISOString() } });
      },

      updateProfile(patch) {
        set({ profile: { ...get().profile, ...patch } });
      },

      setSettings(patch) {
        set({ settings: { ...get().settings, ...patch } });
      },

      answerQuestion(id, correct) {
        const s = get();
        const prev = s.quiz[id];
        if (prev?.correct || prev?.revealed) return;
        const firstTry = !prev && correct;
        set({ quiz: { ...s.quiz, [id]: { correct, firstTry, attempts: (prev?.attempts ?? 0) + 1 } } });
        if (correct) get().awardXp(firstTry ? 10 : 4, firstTry ? 'Correct on the first try' : 'Got there!');
      },

      revealQuestion(id) {
        const s = get();
        const prev = s.quiz[id];
        if (prev?.correct) return;
        set({ quiz: { ...s.quiz, [id]: { correct: false, firstTry: false, attempts: prev?.attempts ?? 0, revealed: true } } });
      },

      completeLesson(id) {
        const s = get();
        const lesson = lessonById[id];
        if (!lesson || s.lessons[id]) return false;
        const score = lesson.questionIds.filter((q) => s.quiz[q]?.firstTry).length;
        set({ lessons: { ...s.lessons, [id]: { completedAt: new Date().toISOString(), score, total: lesson.questionIds.length } } });
        get().awardXp(lesson.xp, `Completed “${lesson.title}”`);
        return true;
      },

      setLastLesson(id) {
        if (get().lastLessonId !== id) set({ lastLessonId: id });
      },

      attemptProblem(id, correct) {
        const s = get();
        const prev = s.problems[id] ?? { status: 'attempted' as const, attempts: 0, hints: 0 };
        if (prev.status === 'solved') return;
        if (correct) {
          const p = problemById[id];
          const base = p?.xp ?? 20;
          const xp = prev.status === 'revealed' ? 0 : Math.max(5, Math.round(base * Math.pow(0.7, prev.hints)));
          set({ problems: { ...s.problems, [id]: { ...prev, status: 'solved', attempts: prev.attempts + 1, solvedAt: new Date().toISOString(), xp } } });
          if (xp > 0) get().awardXp(xp, `Solved “${p?.title ?? id}”`);
          else get().checkAchievements();
        } else {
          set({ problems: { ...s.problems, [id]: { ...prev, status: prev.status === 'revealed' ? 'revealed' : 'attempted', attempts: prev.attempts + 1 } } });
        }
      },

      takeHint(id) {
        const s = get();
        const prev = s.problems[id] ?? { status: 'attempted' as const, attempts: 0, hints: 0 };
        if (prev.status === 'solved') return;
        set({ problems: { ...s.problems, [id]: { ...prev, hints: prev.hints + 1 } } });
      },

      revealProblem(id) {
        const s = get();
        const prev = s.problems[id] ?? { status: 'attempted' as const, attempts: 0, hints: 0 };
        if (prev.status === 'solved') return;
        set({ problems: { ...s.problems, [id]: { ...prev, status: 'revealed' } } });
      },

      selfGradeProblem(id, solved) {
        if (solved) get().attemptProblem(id, true);
        else get().revealProblem(id);
      },

      passExercise(id) {
        const s = get();
        if (s.exercises[id]) return;
        set({ exercises: { ...s.exercises, [id]: new Date().toISOString() } });
        get().awardXp(30, 'Coding exercise passed');
      },

      visitLab(id) {
        const s = get();
        if (s.labs[id]) return;
        set({ labs: { ...s.labs, [id]: new Date().toISOString() } });
        get().awardXp(15, 'New lab explored');
      },

      reviewCard(id, grade) {
        const s = get();
        const prev = s.cards[id] ?? { box: 0, due: dayKey(), reviews: 0, lapses: 0 };
        let box = prev.box;
        let interval: number;
        if (grade === 'again') {
          box = 1;
          interval = 0;
        } else if (grade === 'hard') {
          box = Math.max(1, box);
          interval = Math.max(1, Math.floor(CARD_INTERVALS[box - 1] / 2));
        } else {
          box = Math.min(6, box + (grade === 'good' ? 1 : 2));
          interval = CARD_INTERVALS[box - 1];
        }
        const due = addDays(dayKey(), interval);
        set({
          cards: { ...s.cards, [id]: { box, due, reviews: prev.reviews + 1, lapses: prev.lapses + (grade === 'again' ? 1 : 0) } },
          cardReviews: s.cardReviews + 1,
        });
        get().awardXp(2, 'Flashcard reviewed');
      },

      recordNapkin(r) {
        const s = get();
        const best = Math.max(s.napkin.best[r.mode] ?? -Infinity, r.score);
        set({
          napkin: {
            best: { ...s.napkin.best, [r.mode]: best },
            history: [...s.napkin.history, { ...r, at: new Date().toISOString() }].slice(-100),
          },
        });
        const xp = Math.min(60, Math.max(0, r.correct * 3));
        if (xp > 0) get().awardXp(xp, 'Napkin math practice');
        else get().checkAchievements();
      },

      recordDoctor(score, total) {
        const d = get().doctor;
        const perfect = total > 0 && score === total;
        set({ doctor: { games: d.games + 1, best: Math.max(d.best, score), perfect: d.perfect + (perfect ? 1 : 0) } });
        const xp = 10 + score * 4;
        get().awardXp(xp, perfect ? 'Every training run diagnosed!' : 'Training Run Doctor');
      },

      recordMock(score, total, role) {
        const s = get();
        set({
          mock: {
            sessions: s.mock.sessions + 1,
            best: Math.max(s.mock.best, score),
            history: [...s.mock.history, { at: new Date().toISOString(), score, total, role }].slice(-50),
          },
        });
        get().awardXp(10 + score * 8, 'Mock interview completed');
      },

      startProject(id) {
        const s = get();
        if (s.projects[id]) return;
        set({ projects: { ...s.projects, [id]: { steps: {}, hints: {}, startedAt: new Date().toISOString() } } });
      },

      passProjectStep(projectId, stepId, xp, title) {
        const s = get();
        const rec = s.projects[projectId] ?? { steps: {}, hints: {}, startedAt: new Date().toISOString() };
        if (rec.steps[stepId]) return;
        set({ projects: { ...s.projects, [projectId]: { ...rec, steps: { ...rec.steps, [stepId]: new Date().toISOString() } } } });
        // Hints cost a little XP, never the step itself.
        const earned = Math.max(Math.round(xp / 2), Math.round(xp * Math.pow(0.85, rec.hints[stepId] ?? 0)));
        get().awardXp(earned, `Project step done: “${title}”`);
      },

      takeProjectHint(projectId, stepId) {
        const s = get();
        const rec = s.projects[projectId] ?? { steps: {}, hints: {}, startedAt: new Date().toISOString() };
        set({ projects: { ...s.projects, [projectId]: { ...rec, hints: { ...rec.hints, [stepId]: (rec.hints[stepId] ?? 0) + 1 } } } });
      },

      completeProject(projectId, title) {
        const s = get();
        const rec = s.projects[projectId];
        if (!rec || rec.completedAt) return;
        set({ projects: { ...s.projects, [projectId]: { ...rec, completedAt: new Date().toISOString() } } });
        get().awardXp(250, `Project finished: “${title}”`);
      },

      markProjectExported(projectId) {
        const s = get();
        const rec = s.projects[projectId];
        if (!rec) return;
        const first = !rec.exportedAt;
        set({ projects: { ...s.projects, [projectId]: { ...rec, exportedAt: new Date().toISOString() } } });
        if (first) get().awardXp(50, 'Project exported for GitHub');
        else get().checkAchievements();
      },

      recordExam(trackId, attempt, seen) {
        const s = get();
        const prev = s.exams[trackId] ?? { attempts: [], best: 0, seen: [] };
        const firstPass = attempt.passed && !prev.passedAt;
        set({
          exams: {
            ...s.exams,
            [trackId]: {
              attempts: [...prev.attempts, attempt].slice(-20),
              best: Math.max(prev.best, attempt.score),
              passedAt: prev.passedAt ?? (attempt.passed ? attempt.at : undefined),
              seen: [...new Set([...prev.seen, ...seen])],
            },
          },
        });
        const xp = firstPass ? 200 : 20 + Math.round(attempt.score / 5);
        get().awardXp(xp, firstPass ? 'Exam passed!' : 'Exam completed');
      },

      recordGauntlet(score, bestStreak) {
        const g = get().drills;
        set({
          drills: {
            ...g,
            gauntlet: { games: g.gauntlet.games + 1, best: Math.max(g.gauntlet.best, score), bestStreak: Math.max(g.gauntlet.bestStreak, bestStreak) },
          },
        });
        const xp = Math.min(60, score);
        if (xp > 0) get().awardXp(xp, 'Metrics & Probability Gauntlet');
        else get().checkAchievements();
      },

      recordShapes(correct) {
        const g = get().drills;
        set({ drills: { ...g, shapes: { games: g.shapes.games + 1, best: Math.max(g.shapes.best, correct) } } });
        const xp = Math.min(40, correct * 2);
        if (xp > 0) get().awardXp(xp, 'Tensor Shape Sprint');
        else get().checkAchievements();
      },

      setNote(lessonId, text) {
        const notes = { ...get().notes };
        if (text.trim()) notes[lessonId] = { text, updatedAt: new Date().toISOString() };
        else delete notes[lessonId];
        set({ notes });
        get().checkAchievements();
      },

      recordPlacement(r) {
        const first = !get().placement;
        set({ placement: { ...r, at: new Date().toISOString() } });
        if (first) get().awardXp(25, 'Placement quiz finished');
        else get().checkAchievements();
      },

      recordRound(r, seen) {
        const s = get();
        set({
          rounds: {
            history: [...s.rounds.history, { ...r, at: new Date().toISOString() }].slice(-50),
            seen: [...new Set([...s.rounds.seen, ...seen])],
          },
        });
        get().awardXp(10 + 30 * r.solved, r.solved === r.total && r.total > 0 ? 'Coding round cleared!' : 'Coding round completed');
      },

      recordLoop(r) {
        const s = get();
        set({ loops: { history: [...s.loops.history, { ...r, at: new Date().toISOString() }].slice(-30) } });
        get().awardXp(50 + Math.round(r.score), 'Interview loop completed');
      },

      markVersionSeen(version) {
        set({ lastSeenVersion: version });
      },

      checkAchievements() {
        const s = get();
        const fresh = ACHIEVEMENTS.filter((a) => !s.achievements[a.id] && a.test(s));
        if (!fresh.length) return;
        const now = new Date().toISOString();
        set({ achievements: { ...s.achievements, ...Object.fromEntries(fresh.map((a) => [a.id, now])) } });
        const ui = useUI.getState();
        for (const a of fresh) ui.pushToast({ kind: 'achievement', title: a.title, body: a.description, icon: a.icon });
        const bonus = fresh.reduce((n, a) => n + a.xp, 0);
        if (bonus > 0) get().awardXp(bonus, 'Achievement bonus');
      },

      settleAchievements() {
        for (let count = 0; ; ) {
          const s = get();
          const fresh = ACHIEVEMENTS.filter((a) => !s.achievements[a.id] && a.test(s));
          if (!fresh.length) return count;
          count += fresh.length;
          const now = new Date().toISOString();
          const bonus = fresh.reduce((n, a) => n + a.xp, 0);
          const device = s.device || newDeviceId();
          const mine = s.ledger[device] ?? {};
          // The bonus belongs to no day: importing isn't studying, so it mustn't extend a streak.
          set({
            achievements: { ...s.achievements, ...Object.fromEntries(fresh.map((a) => [a.id, now])) },
            xp: s.xp + bonus,
            ledger: { ...s.ledger, [device]: { ...mine, [UNDATED]: (mine[UNDATED] ?? 0) + bonus } },
            device,
          });
        }
      },

      resetAll() {
        set({ ...initialData() });
      },
    }),
    {
      name: 'aimlify-progress',
      version: 1,
      storage: createJSONStorage(() => durableStorage),
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<ProgressData>;
        const base = initialData();
        return withLedger({
          ...current,
          ...p,
          ledger: { ...p.ledger },
          profile: { ...base.profile, ...p.profile },
          settings: { ...base.settings, ...p.settings },
          napkin: { ...base.napkin, ...p.napkin },
          doctor: { ...base.doctor, ...p.doctor },
          mock: { ...base.mock, ...p.mock },
          projects: { ...base.projects, ...p.projects },
          exams: { ...base.exams, ...p.exams },
          drills: {
            gauntlet: { ...base.drills.gauntlet, ...p.drills?.gauntlet },
            shapes: { ...base.drills.shapes, ...p.drills?.shapes },
          },
          notes: { ...base.notes, ...p.notes },
          placement: p.placement ?? base.placement,
          rounds: { ...base.rounds, ...p.rounds },
          loops: { ...base.loops, ...p.loops },
          streak: { ...base.streak, ...p.streak },
        });
      },
    },
  ),
);

/** The streak as it stands today (a missed day means it has lapsed). */
export function liveStreak(streak: ProgressData['streak'], today = dayKey()): number {
  if (!streak.lastDate) return 0;
  if (streak.lastDate === today || streak.lastDate === addDays(today, -1)) return streak.current;
  return 0;
}

/** The lesson to go on with: the one opened last, or else the first unfinished one after it. */
export function upNext(s: Pick<ProgressData, 'lessons' | 'lastLessonId'>) {
  const last = s.lastLessonId ? lessonById[s.lastLessonId] : undefined;
  return lessons.find((l) => l.globalIndex >= (last?.globalIndex ?? 0) && !s.lessons[l.id]) ?? lessons.find((l) => !s.lessons[l.id]);
}

export function dueCards(cards: Record<string, CardRecord>, ids: string[], today = dayKey()): { due: string[]; fresh: string[] } {
  const due: string[] = [];
  const fresh: string[] = [];
  for (const id of ids) {
    const c = cards[id];
    if (!c) fresh.push(id);
    else if (c.due <= today) due.push(id);
  }
  return { due, fresh };
}
