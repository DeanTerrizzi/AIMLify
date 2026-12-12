import { CURRICULUM, PROBLEM_TOPICS } from './curriculum';
import type { LessonMeta } from './lessonMeta';
import { parseBlocks, parseExercise, parseFrontmatter } from './parser';
import type { ContentIssue, Deck, Flashcard, Lesson, LessonBody, Module, Problem, Track, TrackId } from './types';

/** Lesson summaries, built at compile time by the lesson-meta plugin (content-plugin.mts). */
const lessonMetas = import.meta.glob('./lessons/**/*.md', { query: '?lesson-meta', import: 'default', eager: true }) as Record<string, LessonMeta>;
/** Lesson Markdown, one chunk per lesson, loaded when the lesson is opened. */
const lessonSources = import.meta.glob('./lessons/**/*.md', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
/** Problems and flashcard decks, parsed at build time by the content plugin (parseProblemFile, parseDeckFile). */
const problemFiles = import.meta.glob('./problems/*.md', { query: '?problems', import: 'default', eager: true }) as Record<string, { problems: Problem[]; issues: ContentIssue[] }>;
const deckFiles = import.meta.glob('./flashcards/*.md', { query: '?deck', import: 'default', eager: true }) as Record<string, Deck>;

export const contentIssues: ContentIssue[] = [];

/* --------------------------------- Lessons --------------------------------- */

function loadLessons(): Map<string, Lesson[]> {
  const byModule = new Map<string, Lesson[]>();
  const seen = new Set<string>();
  const entries = Object.entries(lessonMetas).sort(([a], [b]) => a.localeCompare(b));
  for (const [path, meta] of entries) {
    const parts = path.replace(/^\.\/lessons\//, '').split('/');
    if (parts.length !== 3) {
      contentIssues.push({ file: path, message: 'Lessons must live at lessons/<track>/<module>/<file>.md' });
      continue;
    }
    const [trackId, moduleId] = parts;
    if (seen.has(meta.id)) contentIssues.push({ file: path, message: `Duplicate lesson id "${meta.id}"` });
    seen.add(meta.id);
    for (const message of meta.issues) contentIssues.push({ file: path, message });
    const lesson: Lesson = {
      id: meta.id,
      title: meta.title,
      summary: meta.summary,
      minutes: meta.minutes,
      xp: meta.xp,
      tags: meta.tags,
      added: meta.added,
      trackId: trackId as TrackId,
      moduleId,
      order: 0,
      globalIndex: 0,
      questionIds: meta.questionIds,
      exerciseIds: meta.exerciseIds,
      headings: meta.headings,
      source: path,
    };
    const list = byModule.get(moduleId) ?? [];
    list.push(lesson);
    byModule.set(moduleId, list);
  }
  return byModule;
}

const lessonsByModule = loadLessons();

export const tracks: Track[] = [];
export const modules: Module[] = [];
export const lessons: Lesson[] = [];

for (const t of CURRICULUM) {
  const trackModules: Module[] = t.modules.map((m, index) => {
    const ls = lessonsByModule.get(m.id) ?? [];
    ls.forEach((l, i) => {
      l.order = i;
      if (l.trackId !== t.id) contentIssues.push({ file: l.source, message: `Module ${m.id} belongs to track ${t.id}` });
    });
    return { ...m, trackId: t.id, lessons: ls, index };
  });
  const track: Track = { ...t, modules: trackModules, lessonCount: trackModules.reduce((n, m) => n + m.lessons.length, 0) };
  tracks.push(track);
  modules.push(...trackModules);
  for (const m of trackModules) lessons.push(...m.lessons);
}
lessons.forEach((l, i) => (l.globalIndex = i));

const knownModules = new Set(modules.map((m) => m.id));
for (const [moduleId, ls] of lessonsByModule) {
  if (!knownModules.has(moduleId)) contentIssues.push({ file: ls[0].source, message: `Module "${moduleId}" is not declared in curriculum.ts` });
}

export const lessonById: Record<string, Lesson> = Object.fromEntries(lessons.map((l) => [l.id, l]));
export const moduleById: Record<string, Module> = Object.fromEntries(modules.map((m) => [m.id, m]));
export const trackById: Record<string, Track> = Object.fromEntries(tracks.map((t) => [t.id, t]));

export function nextLesson(id: string): Lesson | undefined {
  const l = lessonById[id];
  return l ? lessons[l.globalIndex + 1] : undefined;
}

export function prevLesson(id: string): Lesson | undefined {
  const l = lessonById[id];
  return l && l.globalIndex > 0 ? lessons[l.globalIndex - 1] : undefined;
}

/* ------------------------------ Lesson bodies ------------------------------ */

const bodies = new Map<string, LessonBody>();
const pendingBodies = new Map<string, Promise<LessonBody>>();

/** The lesson's raw Markdown, front matter included. */
export function loadLessonSource(id: string): Promise<string> {
  const lesson = lessonById[id];
  const load = lesson && lessonSources[lesson.source];
  return load ? load() : Promise.reject(new Error(`Unknown lesson "${id}"`));
}

/** A lesson body if it has already been loaded. */
export function cachedLessonBody(id: string): LessonBody | undefined {
  return bodies.get(id);
}

/** Loads and parses a lesson's content (cached; concurrent calls share one load). */
export function loadLessonBody(id: string): Promise<LessonBody> {
  const done = bodies.get(id);
  if (done) return Promise.resolve(done);
  let pending = pendingBodies.get(id);
  if (!pending) {
    pending = loadLessonSource(id)
      .then((raw) => {
        const blocks = parseBlocks(parseFrontmatter(raw).body, id, { file: lessonById[id].source, issues: [] });
        const body: LessonBody = {
          blocks,
          questions: blocks.flatMap((b) => (b.type === 'quiz' ? b.questions : [])),
          exercises: blocks.flatMap((b) => (b.type === 'exercise' ? [b.exercise] : [])),
        };
        bodies.set(id, body);
        return body;
      })
      .finally(() => pendingBodies.delete(id));
    pendingBodies.set(id, pending);
  }
  return pending;
}

export function loadLessonBodies(ids: readonly string[]): Promise<LessonBody[]> {
  return Promise.all(ids.map(loadLessonBody));
}

/* --------------------------------- Problems -------------------------------- */

export const problems: Problem[] = [];
for (const [, file] of Object.entries(problemFiles).sort(([a], [b]) => a.localeCompare(b))) {
  contentIssues.push(...file.issues);
  problems.push(...file.problems);
}
const problemIds = new Set<string>();
for (const p of problems) {
  if (problemIds.has(p.id)) contentIssues.push({ file: 'problems', message: `Duplicate problem id "${p.id}"` });
  problemIds.add(p.id);
  if (!PROBLEM_TOPICS.some((t) => t.id === p.topic)) contentIssues.push({ file: 'problems', message: `Problem ${p.id} has unknown topic "${p.topic}"` });
}
export const problemById: Record<string, Problem> = Object.fromEntries(problems.map((p) => [p.id, p]));

/** Re-export so pages can parse a coding problem's embedded exercise. */
export { parseExercise };

/* -------------------------------- Flashcards ------------------------------- */

export const decks: Deck[] = Object.entries(deckFiles)
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([, deck]) => deck);
export const cardById: Record<string, Flashcard> = Object.fromEntries(decks.flatMap((d) => d.cards).map((c) => [c.id, c]));
export const allCards: Flashcard[] = decks.flatMap((d) => d.cards);

export const contentStats = {
  lessons: lessons.length,
  modules: modules.length,
  questions: lessons.reduce((n, l) => n + l.questionIds.length, 0),
  exercises: lessons.reduce((n, l) => n + l.exerciseIds.length, 0),
  problems: problems.length,
  cards: allCards.length,
};
