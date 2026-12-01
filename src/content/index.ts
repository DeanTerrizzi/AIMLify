import { CURRICULUM, PROBLEM_TOPICS } from './curriculum';
import { checkMath, extractHeadings, parseBlocks, parseDeck, parseExercise, parseFrontmatter, parseProblems } from './parser';
import type { ContentIssue, Deck, Flashcard, Lesson, Module, Problem, Track, TrackId } from './types';

const lessonSources = import.meta.glob('./lessons/**/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const problemSources = import.meta.glob('./problems/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const deckSources = import.meta.glob('./flashcards/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

export const contentIssues: ContentIssue[] = [];

/* --------------------------------- Lessons --------------------------------- */

function loadLessons(): Map<string, Lesson[]> {
  const byModule = new Map<string, Lesson[]>();
  const seen = new Set<string>();
  const entries = Object.entries(lessonSources).sort(([a], [b]) => a.localeCompare(b));
  for (const [path, raw] of entries) {
    const parts = path.replace(/^\.\/lessons\//, '').split('/');
    if (parts.length !== 3) {
      contentIssues.push({ file: path, message: 'Lessons must live at lessons/<track>/<module>/<file>.md' });
      continue;
    }
    const [trackId, moduleId, file] = parts;
    const { meta, body } = parseFrontmatter(raw);
    const id = meta.id || file.replace(/^\d+-/, '').replace(/\.md$/, '');
    if (seen.has(id)) contentIssues.push({ file: path, message: `Duplicate lesson id "${id}"` });
    seen.add(id);
    const ctx = { file: path, issues: contentIssues };
    checkMath(body, path, contentIssues);
    const blocks = parseBlocks(body, id, ctx);
    const lesson: Lesson = {
      id,
      title: meta.title ?? id,
      summary: meta.summary ?? '',
      minutes: Number(meta.minutes) || 10,
      xp: Number(meta.xp) || 50,
      tags: (meta.tags ?? '').split(',').map((t) => t.trim()).filter(Boolean),
      added: meta.added ?? '0.1.0',
      trackId: trackId as TrackId,
      moduleId,
      order: 0,
      globalIndex: 0,
      blocks,
      questions: blocks.flatMap((b) => (b.type === 'quiz' ? b.questions : [])),
      exercises: blocks.flatMap((b) => (b.type === 'exercise' ? [b.exercise] : [])),
      headings: extractHeadings(blocks),
      source: path,
    };
    if (!meta.title) contentIssues.push({ file: path, message: 'Missing title in front matter' });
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

/* --------------------------------- Problems -------------------------------- */

export const problems: Problem[] = [];
for (const [path, raw] of Object.entries(problemSources).sort(([a], [b]) => a.localeCompare(b))) {
  const topic = path.split('/').pop()!.replace(/\.md$/, '').replace(/^\d+-/, '');
  const parsed = parseProblems(raw, topic, { file: path, issues: contentIssues });
  for (const p of parsed) checkMath(`${p.prompt}\n\n${p.solution}`, `${path}#${p.id}`, contentIssues);
  problems.push(...parsed);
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

export const decks: Deck[] = [];
for (const [path, raw] of Object.entries(deckSources).sort(([a], [b]) => a.localeCompare(b))) {
  const fallbackId = path.split('/').pop()!.replace(/\.md$/, '').replace(/^\d+-/, '');
  const { meta, cards } = parseDeck(raw, fallbackId);
  decks.push({
    id: meta.id || fallbackId,
    title: meta.title ?? fallbackId,
    description: meta.description ?? '',
    icon: meta.icon ?? 'Layers',
    cards,
  });
}
export const cardById: Record<string, Flashcard> = Object.fromEntries(decks.flatMap((d) => d.cards).map((c) => [c.id, c]));
export const allCards: Flashcard[] = decks.flatMap((d) => d.cards);

export const contentStats = {
  lessons: lessons.length,
  modules: modules.length,
  questions: lessons.reduce((n, l) => n + l.questions.length, 0),
  exercises: lessons.reduce((n, l) => n + l.exercises.length, 0),
  problems: problems.length,
  cards: allCards.length,
};
