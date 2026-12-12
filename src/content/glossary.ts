/**
 * The glossary: short definitions in AIMLify's own words, each linked to the lesson that teaches the idea.
 *
 * src/content/glossary.md is a list of entries separated by blank lines. Each entry starts with
 *
 *   term: Cross-entropy
 *   aka: log loss, negative log-likelihood        (optional, comma-separated)
 *   lesson: entropy-cross-entropy                 (optional lesson id)
 *   One to three sentences of Markdown (math allowed).
 */
import raw from './glossary.md?raw';
import { lessonById } from './index';
import { slugify } from '@/lib/util';
import type { ContentIssue } from './types';

export interface GlossaryEntry {
  term: string;
  slug: string;
  aka: string[];
  lesson?: string;
  definition: string;
  /** Upper-case first letter, or "#" for terms that start with a digit or symbol. */
  letter: string;
}

export const glossaryIssues: ContentIssue[] = [];

export function parseGlossary(text: string, issues: ContentIssue[] = []): GlossaryEntry[] {
  const out: GlossaryEntry[] = [];
  const chunks = text.replace(/\r\n/g, '\n').split(/\n(?=term:)/);
  for (const chunk of chunks) {
    const lines = chunk.trim().split('\n');
    if (!lines[0]?.startsWith('term:')) continue;
    const term = lines[0].slice(5).trim();
    let aka: string[] = [];
    let lesson: string | undefined;
    let i = 1;
    for (; i < lines.length; i++) {
      const m = lines[i].match(/^(aka|lesson):\s*(.*)$/);
      if (!m) break;
      if (m[1] === 'aka')
        aka = m[2]
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
      else lesson = m[2].trim() || undefined;
    }
    const definition = lines.slice(i).join('\n').trim();
    if (!term) issues.push({ file: 'glossary.md', message: 'An entry has an empty term' });
    if (!definition) issues.push({ file: 'glossary.md', message: `"${term}" has no definition` });
    const first = term[0]?.toUpperCase() ?? '#';
    out.push({ term, slug: slugify(term, 60), aka, lesson, definition, letter: /[A-Z]/.test(first) ? first : '#' });
  }
  return out.sort((a, b) => a.term.localeCompare(b.term, 'en', { sensitivity: 'base' }));
}

export const glossary: GlossaryEntry[] = parseGlossary(raw, glossaryIssues);

const seen = new Set<string>();
for (const g of glossary) {
  if (seen.has(g.slug)) glossaryIssues.push({ file: 'glossary.md', message: `Duplicate term "${g.term}"` });
  seen.add(g.slug);
  if (g.lesson && !lessonById[g.lesson]) glossaryIssues.push({ file: 'glossary.md', message: `"${g.term}" links to unknown lesson "${g.lesson}"` });
}

export const glossaryBySlug: Record<string, GlossaryEntry> = Object.fromEntries(glossary.map((g) => [g.slug, g]));
