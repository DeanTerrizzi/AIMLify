import { beforeAll, describe, expect, it } from 'vitest';
import katex from 'katex';
import { cachedLessonBody, lessonById, lessons, loadLessonBodies, moduleById, problems } from '../src/content';
import { glossary, glossaryIssues, parseGlossary } from '../src/content/glossary';
import { LOOPS, RUBRICS } from '../src/content/loops';
import { PLACEMENT, placementBand } from '../src/content/placement';
import { READINGS, SHELF } from '../src/content/readings';
import { drawFresh, drawSlots, gradableIn, loopScore, openIn, ROUND_FORMATS, slotPool } from '../src/lib/rounds';
import { displayFormulas, sheetFor, sheetToMarkdown } from '../src/pages/CheatSheet';
import { notesToMarkdown } from '../src/pages/Notes';
import { KATEX_MACROS_PLAIN } from './katex-macros';

const compiles = (expr: string) => {
  try {
    katex.renderToString(expr, { throwOnError: true, strict: 'ignore', macros: { ...KATEX_MACROS_PLAIN } });
    return true;
  } catch {
    return false;
  }
};

describe('glossary', () => {
  it('parses without issues and links to real lessons', () => {
    expect(glossaryIssues.map((i) => i.message)).toEqual([]);
    expect(glossary.length).toBeGreaterThan(0);
    for (const g of glossary) if (g.lesson) expect(lessonById[g.lesson], g.term).toBeTruthy();
  });

  it('parses aliases, lessons and multi-line definitions', () => {
    const [g] = parseGlossary('term: Dropout\naka: drop-out, dropconnect-ish\nlesson: training-tricks\nRandomly zeroes units.\nSecond line.');
    expect(g.term).toBe('Dropout');
    expect(g.aka).toEqual(['drop-out', 'dropconnect-ish']);
    expect(g.lesson).toBe('training-tricks');
    expect(g.definition).toBe('Randomly zeroes units.\nSecond line.');
    expect(g.letter).toBe('D');
  });

  it('every formula in a definition compiles', () => {
    const bad = glossary.flatMap((g) => [...g.definition.matchAll(/\$([^$\n]+?)\$/g)].map((m) => m[1]).filter((e) => !compiles(e)).map((e) => `${g.term}: ${e}`));
    expect(bad).toEqual([]);
  });
});

describe('readings', () => {
  it('only name real modules and use https links', () => {
    for (const [moduleId, list] of Object.entries(READINGS)) {
      expect(moduleById[moduleId], moduleId).toBeTruthy();
      for (const r of list) if (r.url) expect(r.url, r.title).toMatch(/^https?:\/\//);
    }
    expect(SHELF.length).toBeGreaterThan(10);
  });
});

describe('placement quiz', () => {
  it('has four bands of three questions that start in real modules', () => {
    expect(PLACEMENT).toHaveLength(4);
    for (const b of PLACEMENT) {
      expect(b.questions).toHaveLength(3);
      expect(moduleById[b.startModule], b.startModule).toBeTruthy();
      for (const q of b.questions) expect(q.choices.length).toBeGreaterThanOrEqual(3);
    }
  });

  it('places you at the first band you do not pass', () => {
    expect(placementBand([3, 3, 1, 0])).toBe(2);
    expect(placementBand([1, 3, 3, 3])).toBe(0);
    expect(placementBand([2, 2, 2, 2])).toBe(4);
  });
});

describe('coding rounds', () => {
  it('every format can be filled from the bank', () => {
    for (const f of ROUND_FORMATS) for (const slot of f.slots) expect(slotPool(slot, problems).length, `${f.id}`).toBeGreaterThan(0);
  });

  it('draws one distinct problem per slot, unseen first, and keeps assisted problems apart', () => {
    const algo = ROUND_FORMATS.find((f) => f.id === 'algorithms')!;
    const ids = drawSlots(algo.slots, problems, new Set(), 'seed');
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(2);
    for (const id of ids) expect(problems.find((p) => p.id === id)?.assisted).toBeFalsy();
    const pool = slotPool(algo.slots[0], problems);
    const seen = new Set(pool.slice(0, pool.length - 1).map((p) => p.id));
    expect(drawSlots([algo.slots[0]], problems, seen, 'x')[0]).toBe(pool[pool.length - 1].id);
  });

  it('drawFresh prefers unseen items and never repeats', () => {
    const items = ['a', 'b', 'c', 'd'].map((id) => ({ id }));
    const got = drawFresh(items, 3, new Set(['a', 'b']), 's').map((x) => x.id);
    expect(got.slice(0, 2).sort()).toEqual(['c', 'd']);
    expect(new Set(got).size).toBe(3);
  });
});

describe('interview loops', () => {
  it('every round of every loop has material to draw', () => {
    for (const loop of LOOPS) {
      for (const r of loop.rounds) {
        if (r.kind === 'coding') expect(r.slots.concat(r.fallback ?? []).some((s) => slotPool(s, problems).length > 0), `${loop.role} ${r.title}`).toBe(true);
        if (r.kind === 'quiz') expect(gradableIn(r.topics, problems).length, `${loop.role} ${r.title}`).toBeGreaterThanOrEqual(r.count * 2);
        if (r.kind === 'design') expect(openIn(r.topics, problems).length, `${loop.role} ${r.title}`).toBeGreaterThan(2);
      }
      for (const id of Object.values(loop.study)) expect(lessonById[id!], `${loop.role} study ${id}`).toBeTruthy();
    }
    expect(Object.values(RUBRICS).every((r) => r.length >= 5)).toBe(true);
  });

  it('scores a loop as the average of its rounds', () => {
    expect(loopScore([100, 50, 75, 75])).toBe(75);
    expect(loopScore([])).toBe(0);
  });
});

describe('cheat sheets and notes', () => {
  it('extracts display formulas outside code fences', () => {
    expect(displayFormulas('a $$x^2$$ b\n```\n$$not$$\n```\n$$\\frac{1}{2}$$')).toEqual(['x^2', '\\frac{1}{2}']);
  });

  beforeAll(async () => {
    await loadLessonBodies(lessons.map((l) => l.id));
  });

  it('every lesson sheet has a summary and its formulas compile', () => {
    const bad: string[] = [];
    for (const l of lessons) {
      const s = sheetFor(l, cachedLessonBody(l.id)!);
      expect(s.summary.length, l.id).toBeGreaterThan(0);
      for (const f of s.formulas) if (!compiles(f)) bad.push(`${l.id}: ${f.slice(0, 60)}`);
    }
    expect(bad).toEqual([]);
    expect(sheetToMarkdown('X', [sheetFor(lessons[0], cachedLessonBody(lessons[0].id)!)])).toContain('# X: cheat sheet');
  });

  it('exports notes in curriculum order with module headings', () => {
    const [a, b] = [lessons[5], lessons[1]];
    const md = notesToMarkdown({ [a.id]: { text: 'second', updatedAt: '' }, [b.id]: { text: 'first', updatedAt: '' }, ghost: { text: 'gone', updatedAt: '' } });
    expect(md.indexOf('first')).toBeLessThan(md.indexOf('second'));
    expect(md).not.toContain('gone');
  });
});
