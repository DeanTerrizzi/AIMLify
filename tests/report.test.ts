import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mistakeUrl } from '../src/components/ReportMistake';
import { allCards, lessons, problems } from '../src/content';

const form = readFileSync('.github/ISSUE_TEMPLATE/mistake.yml', 'utf8');

describe('"Report a mistake" links', () => {
  it('fill in fields that the form on GitHub has, and nothing else', () => {
    const url = new URL(mistakeUrl('Lesson', 'What is “machine learning”? & more', 'what-is-ml'));
    expect(url.origin + url.pathname).toBe('https://github.com/DeanTerrizzi/AIMLify/issues/new');
    const fields = Object.fromEntries(url.searchParams);
    expect(fields).toEqual({ template: 'mistake.yml', title: 'Mistake: What is “machine learning”? & more', where: 'Lesson: What is “machine learning”? & more (what-is-ml)', version: 'test' });
    for (const id of ['where', 'version']) expect(form).toMatch(new RegExp(`^    id: ${id}$`, 'm'));
  });

  it('stay short enough for a web address, whatever the page is called', () => {
    const urls = [...lessons.map((l) => mistakeUrl('Lesson', l.title, l.id)), ...problems.map((p) => mistakeUrl('Problem', p.title, p.id)), ...allCards.map((c) => mistakeUrl('Flashcard', c.front, c.id))];
    expect(Math.max(...urls.map((u) => u.length))).toBeLessThan(2000);
  });
});
