/**
 * Build-time summary of a lesson file: everything the app needs before a lesson is opened.
 * The Vite plugin in content-plugin.mts runs this on every `lesson.md?lesson-meta` import, so the
 * lesson bodies themselves can be split into separate chunks and loaded on demand.
 * Keep this file free of `@/` imports: it is also loaded by the Vite config.
 */
import { checkMath, extractHeadings, parseBlocks, parseFrontmatter } from './parser.ts';
import type { ContentIssue } from './types.ts';

export interface LessonMeta {
  id: string;
  title: string;
  summary: string;
  minutes: number;
  xp: number;
  tags: string[];
  added: string;
  questionIds: string[];
  exerciseIds: string[];
  headings: { id: string; text: string }[];
  /** Problems found while parsing; the content tests require there to be none. */
  issues: string[];
}

/** `path` is the file's path relative to src/content, such as `./lessons/<track>/<module>/01-intro.md`. */
export function summariseLesson(raw: string, path: string): LessonMeta {
  const file = path.split('/').pop() ?? path;
  const { meta, body } = parseFrontmatter(raw);
  const id = meta.id || file.replace(/^\d+-/, '').replace(/\.md$/, '');
  const issues: ContentIssue[] = [];
  checkMath(body, path, issues);
  const blocks = parseBlocks(body, id, { file: path, issues });
  if (!meta.title) issues.push({ file: path, message: 'Missing title in front matter' });
  return {
    id,
    title: meta.title ?? id,
    summary: meta.summary ?? '',
    minutes: Number(meta.minutes) || 10,
    xp: Number(meta.xp) || 50,
    tags: (meta.tags ?? '')
      .split(',')
      .map((t) => t.trim())
      .filter(Boolean),
    added: meta.added ?? '0.1.0',
    questionIds: blocks.flatMap((b) => (b.type === 'quiz' ? b.questions.map((q) => q.id) : [])),
    exerciseIds: blocks.flatMap((b) => (b.type === 'exercise' ? [b.exercise.id] : [])),
    headings: extractHeadings(blocks),
    issues: issues.map((i) => i.message),
  };
}
