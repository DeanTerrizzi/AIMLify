/**
 * Progress saved by every released version opens in this one with nothing lost.
 *
 * Each file in fixtures/saves is two weeks of learning, played through by that version's own code and saved the way
 * it saves. fixtures/released-ids.json lists every id that progress can be stored under. Before a release, add the
 * new version's save and ids: SAVE_AS=0.7.0 npx vitest run tests/old-saves.test.ts
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { allCards, lessons, modules, problems } from '../src/content';
import { exams } from '../src/content/exams';
import { projects } from '../src/content/projects';
import { exportBackup, importBackup, resetEverything } from '../src/lib/backup';
import { readBackup } from '../src/lib/backupFormat';
import { configureFx } from '../src/lib/fx';
import { ACHIEVEMENTS } from '../src/store/achievements';
import { ledgerTotals } from '../src/store/initial';
import { useProgress, type ProgressData } from '../src/store/progress';
import { LABS } from '../src/widgets/registry';

const KEY = 'aimlify-progress';
const DIR = new URL('./fixtures/saves/', import.meta.url);
const IDS = new URL('./fixtures/released-ids.json', import.meta.url);
const saved = new Map<string, string>();

beforeEach(() => {
  configureFx({ sound: false, motion: false, confetti: false });
  saved.clear();
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => saved.get(k) ?? null,
    setItem: (k: string, v: string) => void saved.set(k, v),
    removeItem: (k: string) => void saved.delete(k),
    key: (i: number) => [...saved.keys()][i] ?? null,
    get length() {
      return saved.size;
    },
  });
  resetEverything();
});
afterEach(() => vi.useRealTimers());

/** Starts the app with a save on the device. */
async function open(save: string): Promise<ProgressData> {
  saved.set(KEY, save);
  await useProgress.persist.rehydrate();
  return useProgress.getState();
}

/** Everything in `old` is in `now`. Later versions may add settings, but never change what was there. */
function expectKept(now: ProgressData, old: ProgressData, except: (keyof ProgressData)[] = []) {
  for (const key of Object.keys(old) as (keyof ProgressData)[]) {
    if (except.includes(key)) continue;
    if (key === 'settings' || key === 'profile') expect(now[key]).toMatchObject(old[key]);
    else expect(now[key], key).toEqual(old[key]);
  }
}

/** Two weeks of learning, with a day off, that touches every kind of progress. */
function play() {
  vi.useFakeTimers({ toFake: ['Date'] });
  let clock = 0;
  const tick = () => vi.setSystemTime((clock += 60000));
  const s = () => useProgress.getState();
  for (let day = 0; day < 14; day++) {
    clock = new Date(2026, 11, 1 + day, 18).getTime();
    tick();
    if (day === 0) s().completeOnboarding({ name: 'Ada', avatar: '🦊', experience: 'some', role: 'ml-engineer', dailyGoal: 60 });
    if (day === 4) continue;
    for (const l of [lessons[day * 20], lessons[day * 20 + 10]]) {
      s().setLastLesson(l.id);
      l.questionIds.forEach((id, i) => {
        tick();
        if ((day + i) % 5 === 1) s().answerQuestion(id, false);
        if ((day + i) % 5 === 2) s().revealQuestion(id);
        else if ((day + i) % 5 !== 3) s().answerQuestion(id, true);
      });
      if (l.exerciseIds[0]) s().passExercise(l.exerciseIds[0]);
      s().completeLesson(l.id);
      s().setNote(l.id, `Note on ${l.title}`);
    }
    s().visitLab(LABS[day * 5].id);
    problems.slice(day * 30, day * 30 + 9).forEach((p, i) => {
      tick();
      if (i % 3 === 1) s().takeHint(p.id);
      if (i % 4 === 2) s().attemptProblem(p.id, false);
      if (i % 5 === 3) s().revealProblem(p.id);
      if (i % 5 !== 4) s().attemptProblem(p.id, true);
    });
    allCards.slice(day * 6, day * 6 + 14).forEach((c, i) => s().reviewCard(c.id, (['good', 'again', 'easy', 'hard'] as const)[i % 4]));
    s().recordNapkin({ mode: 'sprint', score: 5 + day, correct: 6 + day, wrong: 1 });
    s().recordDoctor(day % 8, 8);
    s().recordMock(day % 6, 6, 'ml-engineer');
    s().recordGauntlet(10 + day, day);
    s().recordShapes(8 + day);
    const p = projects[day];
    s().startProject(p.id);
    for (const step of p.steps.slice(0, 2 + (day % 3))) s().passProjectStep(p.id, step.id, 40, step.title);
    s().takeProjectHint(p.id, p.steps[0].id);
    if (day === 6) s().completeProject(p.id, p.title);
    if (day === 6) s().markProjectExported(p.id);
    const e = exams[day % exams.length];
    const at = new Date().toISOString();
    s().recordExam(e.trackId, { at, score: 60 + day * 3, points: 20, total: 30, passed: day > 5, seconds: 1500, byTopic: { [e.topics[0].id]: [2, 3] } }, e.topics[0].questions.slice(0, 5).map((q) => q.id));
    s().recordRound({ format: 'phone', solved: 1, total: 2, seconds: 1200 }, problems.slice(day, day + 2).map((x) => x.id));
    s().recordLoop({ role: 'ml-engineer', score: 70 + day, rounds: [{ kind: 'coding', title: 'Coding', score: 75 }] });
  }
  s().recordPlacement({ correct: 5, total: 9, band: 1, startModule: modules[3].id });
  vi.useRealTimers();
}

describe.each(readdirSync(DIR).filter((f) => f.endsWith('.json')))('progress saved by %s', (file) => {
  const save = readFileSync(new URL(file, DIR), 'utf8');
  const old = JSON.parse(save).state as ProgressData;

  it('opens with nothing lost', async () => {
    const now = await open(save);
    expect(Object.keys(old.lessons).length).toBeGreaterThan(20);
    expectKept(now, old);
    expect(ledgerTotals(now.ledger)).toEqual({ xp: old.xp, dailyXp: old.dailyXp });
  });

  it('goes on from there', async () => {
    await open(save);
    const s = useProgress.getState();
    const next = lessons.find((l) => !old.lessons[l.id] && l.exerciseIds[0] && l.questionIds.every((id) => !old.quiz[id]))!;
    s.answerQuestion(next.questionIds[0], true);
    s.passExercise(next.exerciseIds[0]);
    s.completeLesson(next.id);
    s.setNote(next.id, 'New');
    s.visitLab(LABS.find((l) => !old.labs[l.id])!.id);
    s.attemptProblem(problems.find((p) => !old.problems[p.id])!.id, true);
    s.reviewCard(allCards.find((c) => !old.cards[c.id])!.id, 'good');
    s.startProject(projects.find((p) => !old.projects?.[p.id])?.id ?? projects[0].id);
    const now = useProgress.getState();
    expect(now.xp).toBeGreaterThan(old.xp + 100);
    expect(ledgerTotals(now.ledger)).toEqual({ xp: now.xp, dailyXp: now.dailyXp });
    for (const key of ['lessons', 'quiz', 'problems', 'exercises', 'cards', 'labs', 'achievements', 'projects', 'exams', 'notes'] as const) expect(now[key], key).toMatchObject(old[key] ?? {});
    expect(JSON.parse(saved.get(KEY)!).state.xp).toBe(now.xp);
  });

  it('moves to another device through a backup', async () => {
    await open(save);
    const backup = readBackup(exportBackup())!;
    resetEverything();
    expect(useProgress.getState().xp).toBe(0);
    importBackup(backup, 'replace');
    const now = useProgress.getState();
    // The import may complete achievements that the old version didn't have yet, and give their bonus.
    expectKept(now, old, ['xp', 'achievements', 'ledger', 'device', 'settings']);
    expect(now.achievements).toMatchObject(old.achievements);
    expect(now.xp).toBeGreaterThanOrEqual(old.xp);
  });
});

/** Every id that progress is stored under. Quiz and exam questions are numbered, so for those it's how many there are. */
const released = () => ({
  lessons: lessons.map((l) => l.id).sort(),
  exercises: [...lessons.flatMap((l) => l.exerciseIds), ...problems.flatMap((p) => p.exercise?.id ?? []), ...exams.flatMap((e) => e.coding.map((c) => c.id))].sort(),
  problems: problems.map((p) => p.id).sort(),
  cards: allCards.map((c) => c.id).sort(),
  labs: LABS.map((l) => l.id).sort(),
  achievements: ACHIEVEMENTS.map((a) => a.id).sort(),
  projectSteps: projects.flatMap((p) => p.steps.map((s) => `${p.id}/${s.id}`)).sort(),
  questions: Object.fromEntries([...lessons.map((l) => [l.id, l.questionIds.length] as const), ...exams.flatMap((e) => e.topics.map((x) => [x.questions[0].id.replace(/:q1$/, ''), x.questions.length] as const))].sort()),
});

it('still has everything that was ever released, under the same ids', () => {
  const now = released();
  const { questions, ...lists } = JSON.parse(readFileSync(IDS, 'utf8')) as ReturnType<typeof released>;
  const gone = Object.entries(lists).flatMap(([kind, ids]) => ids.filter((id) => !(now[kind as keyof typeof lists] as string[]).includes(id)).map((id) => `${kind}: ${id}`));
  for (const [quiz, n] of Object.entries(questions)) if (!((now.questions[quiz] ?? 0) >= n)) gone.push(`questions: ${quiz}`);
  expect(gone).toEqual([]);
  if (process.env.SAVE_AS) writeFileSync(IDS, `${JSON.stringify(now, null, 1)}\n`);
});

it('opens what this version saves', async () => {
  play();
  const before = structuredClone(JSON.parse(saved.get(KEY)!).state) as ProgressData;
  for (const [key, value] of Object.entries(before)) if (value && typeof value === 'object') expect(Object.keys(value).length, `${key} is empty`).toBeGreaterThan(0);
  const save = saved.get(KEY)!;
  resetEverything();
  expectKept(await open(save), before);
  if (process.env.SAVE_AS) writeFileSync(new URL(`${process.env.SAVE_AS}.json`, DIR), save);
});
