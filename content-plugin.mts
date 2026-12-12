/**
 * Vite plugin that parses AIMLify's content files at build time, so the app doesn't parse them on every start:
 *
 *   ./lessons/…/01-intro.md?lesson-meta   the lesson's front matter, question and exercise ids, and headings
 *                                         (see src/content/lessonMeta.ts); the Markdown itself loads when the
 *                                         lesson is opened
 *   ./problems/17-causal.md?problems      { problems, issues } (parseProblemFile in src/content/parser.ts)
 *   ./flashcards/13-….md?deck             the deck (parseDeckFile)
 *   ./exams/01-input-layer.md?exam        the parsed exam (src/content/examFormat.ts); exams.ts checks its ids
 *
 * Content problems are also printed as build warnings; the tests fail on them.
 */
import { readFileSync } from 'node:fs';
import type { Plugin } from 'vite';
import { parseExamFile } from './src/content/examFormat.ts';
import { summariseLesson } from './src/content/lessonMeta.ts';
import { parseDeckFile, parseProblemFile } from './src/content/parser.ts';
import type { ContentIssue } from './src/content/types.ts';

type Kind = 'lesson-meta' | 'problems' | 'deck' | 'exam';
const KINDS: Record<Kind, string> = { 'lesson-meta': 'lessons', problems: 'problems', deck: 'flashcards', exam: 'exams' };

/**
 * Plain object literals: measured under CPU throttling, JSON.parse('…') was no faster here and made the
 * start-up chunk about 60 KB bigger.
 */
const asModule = (value: unknown) => `export default ${JSON.stringify(value)};`;

export function lessonMetaPlugin(): Plugin {
  return {
    name: 'aimlify-content',
    enforce: 'pre',
    load(id) {
      const [file, query] = id.split('?');
      if (!query) return null;
      const params = new URLSearchParams(query);
      const kind = (Object.keys(KINDS) as Kind[]).find((k) => params.has(k));
      if (!kind) return null;
      this.addWatchFile(file);
      const dir = KINDS[kind];
      const at = file.lastIndexOf(`/${dir}/`);
      if (at < 0) this.error(`?${kind} only works on files under ${dir}/: ${file}`);
      const rel = `.${file.slice(at)}`;
      const raw = readFileSync(file, 'utf8');
      const warn = (issues: { message: string; file?: string }[]) => {
        for (const issue of issues) this.warn(`${issue.file ?? rel}: ${issue.message}`);
      };
      switch (kind) {
        case 'lesson-meta': {
          const meta = summariseLesson(raw, rel);
          warn(meta.issues.map((message) => ({ message })));
          return `export default ${JSON.stringify(meta)};`;
        }
        case 'problems': {
          const parsed = parseProblemFile(rel, raw);
          warn(parsed.issues as ContentIssue[]);
          return asModule(parsed);
        }
        case 'deck':
          return asModule(parseDeckFile(rel, raw));
        case 'exam': {
          const parsed = parseExamFile(rel, raw);
          warn(parsed.issues);
          return asModule(parsed);
        }
      }
    },
  };
}
