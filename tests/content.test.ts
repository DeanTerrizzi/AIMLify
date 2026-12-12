import { beforeAll, describe, expect, it } from 'vitest';
import katex from 'katex';
import { cachedLessonBody, contentIssues, decks, lessons, loadLessonBodies, problems, tracks } from '../src/content';
import { extractHeadings } from '../src/content/parser';
import type { Lesson, LessonBody } from '../src/content/types';
import { KATEX_MACROS_PLAIN } from './katex-macros';
import { LABS, labById } from '../src/widgets/registry';

/** Extract inline and display math from Markdown (skipping code fences and escaped dollars). */
function extractMath(md: string): string[] {
  const out: string[] = [];
  const text = md
    .split('\n')
    .reduce<{ lines: string[]; fence: boolean }>(
      (acc, line) => {
        if (/^\s{0,3}(```|~~~)/.test(line)) acc.fence = !acc.fence;
        else if (!acc.fence) acc.lines.push(line);
        return acc;
      },
      { lines: [], fence: false },
    )
    .lines.join('\n')
    .replace(/`[^`\n]*`/g, '')
    .replace(/\\\$/g, '');
  const display = /\$\$([\s\S]+?)\$\$/g;
  let rest = text.replace(display, (_, m: string) => {
    out.push(m);
    return ' ';
  });
  rest = rest.replace(/\$([^$\n]+?)\$/g, (_, m: string) => {
    out.push(m);
    return ' ';
  });
  return out;
}

beforeAll(async () => {
  await loadLessonBodies(lessons.map((l) => l.id));
});

const bodyOf = (l: Lesson): LessonBody => cachedLessonBody(l.id)!;

function allMarkdown(): { where: string; text: string }[] {
  const items: { where: string; text: string }[] = [];
  for (const l of lessons) {
    for (const b of bodyOf(l).blocks) {
      if (b.type === 'md' || b.type === 'callout' || b.type === 'reveal') items.push({ where: l.source, text: b.text });
      if (b.type === 'quiz')
        for (const q of b.questions) {
          items.push({ where: `${l.source} ${q.id}`, text: [q.prompt, q.explanation ?? '', q.hint ?? '', ...q.choices.map((c) => c.text)].join('\n\n') });
        }
      if (b.type === 'exercise') items.push({ where: `${l.source} ${b.exercise.id}`, text: [b.exercise.prompt, b.exercise.hint ?? ''].join('\n\n') });
    }
  }
  for (const p of problems) items.push({ where: `problem ${p.id}`, text: [p.prompt, p.solution, ...p.hints, ...p.choices.map((c) => c.text)].join('\n\n') });
  for (const d of decks) for (const c of d.cards) items.push({ where: `deck ${d.id}`, text: `${c.front}\n\n${c.back}` });
  for (const lab of LABS) items.push({ where: `lab ${lab.id}`, text: [lab.description, ...lab.experiments].join('\n\n') });
  return items;
}

describe('content', () => {
  it('parses without issues', () => {
    expect(contentIssues.map((i) => `${i.file}: ${i.message}`)).toEqual([]);
  });

  it('has lessons in every declared module', () => {
    for (const t of tracks) for (const m of t.modules) expect(m.lessons.length, `${m.id} has no lessons`).toBeGreaterThan(0);
  });

  it('has unique lesson ids and valid quizzes', () => {
    const ids = new Set<string>();
    for (const l of lessons) {
      expect(ids.has(l.id), `duplicate ${l.id}`).toBe(false);
      ids.add(l.id);
      expect(bodyOf(l).questions.length, `${l.id} should have a quiz`).toBeGreaterThan(0);
      for (const q of bodyOf(l).questions) {
        if (q.kind === 'numeric') expect(Number.isFinite(q.answer), `${q.id} answer`).toBe(true);
        else {
          expect(q.choices.length, `${q.id} choices`).toBeGreaterThanOrEqual(2);
          expect(q.choices.some((c) => c.correct), `${q.id} needs a correct choice`).toBe(true);
        }
      }
    }
  });

  it('only embeds known widgets', () => {
    for (const l of lessons)
      for (const b of bodyOf(l).blocks) if (b.type === 'widget') expect(labById[b.id], `${l.id} embeds unknown widget ${b.id}`).toBeTruthy();
  });

  it('compile-time lesson summaries match the lessons as parsed at runtime', () => {
    // Progress, badges and the table of contents use the summary; the page renders the parsed body.
    for (const l of lessons) {
      const body = bodyOf(l);
      expect(l.questionIds, l.id).toEqual(body.questions.map((q) => q.id));
      expect(l.exerciseIds, l.id).toEqual(body.exercises.map((e) => e.id));
      expect(l.headings, l.id).toEqual(extractHeadings(body.blocks));
    }
  });

  it('labs reference real lessons', () => {
    const ids = new Set(lessons.map((l) => l.id));
    const missing = LABS.flatMap((lab) => (lab.related ?? []).filter((id) => !ids.has(id)).map((id) => `${lab.id} -> ${id}`));
    expect(missing).toEqual([]);
  });

  it('problems are well formed', () => {
    for (const p of problems) {
      if (p.kind === 'numeric') expect(Number.isFinite(p.answer), p.id).toBe(true);
      if (p.kind === 'choice') expect(p.choices.filter((c) => c.correct).length, p.id).toBe(1);
      if (p.kind === 'code') expect(p.exercise?.tests, p.id).toBeTruthy();
      expect(p.solution.length, `${p.id} solution`).toBeGreaterThan(20);
    }
  });

  it('every math expression compiles with KaTeX', () => {
    const errors: string[] = [];
    for (const { where, text } of allMarkdown()) {
      for (const expr of extractMath(text)) {
        try {
          katex.renderToString(expr, { throwOnError: true, strict: 'ignore', macros: { ...KATEX_MACROS_PLAIN } });
        } catch (e) {
          errors.push(`${where}: ${(e as Error).message.split('\n')[0]} in "${expr.slice(0, 80)}"`);
        }
      }
    }
    expect(errors).toEqual([]);
  });
});
