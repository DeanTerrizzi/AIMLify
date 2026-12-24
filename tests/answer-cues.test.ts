import { beforeAll, describe, expect, it } from 'vitest';
import { cachedLessonBody, lessons, loadLessonBodies, problems, tracks } from '../src/content';
import { exams } from '../src/content/exams';
import type { Choice } from '../src/content/types';

/**
 * A multiple-choice question should test the subject, not test-taking. Writers tend to make the right option the longest,
 * because it carries the careful wording, and then "pick the longest one" passes an exam without any knowledge. These
 * tests answer every one-answer question by length alone and fail if that does clearly better than guessing.
 *
 * When one fails, shorten the right option and move the detail into the explanation, or give a wrong option a specific,
 * plausible reason. A wrong option must stay definitely wrong.
 */
const MARGIN = 0.08;

/** Roughly how long an option looks: markup removed, and each LaTeX command counted as one character. */
function visibleLength(text: string): number {
  return text
    .replace(/\\(text|mathrm|mathbf|operatorname|mathbb|mathcal|hat|bar|tilde)\{([^{}]*)\}/g, '$2')
    .replace(/\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/g, '$1/$2')
    .replace(/\\[a-zA-Z]+/g, 'x')
    .replace(/\\./g, '')
    .replace(/[$`*{}^_]/g, '')
    .replace(/\s+/g, ' ')
    .trim().length;
}

/** The share of questions that each rule gets right, with ties broken by guessing. */
function scores(questions: Choice[][]): { longest: number; shortest: number; guessing: number; count: number } {
  let longest = 0;
  let shortest = 0;
  let guessing = 0;
  for (const choices of questions) {
    const lengths = choices.map((c) => visibleLength(c.text));
    const share = (target: number) => {
      const picked = choices.filter((_, i) => lengths[i] === target);
      return picked.filter((c) => c.correct).length / picked.length;
    };
    longest += share(Math.max(...lengths));
    shortest += share(Math.min(...lengths));
    guessing += 1 / choices.length;
  }
  const n = questions.length;
  return { longest: longest / n, shortest: shortest / n, guessing: guessing / n, count: n };
}

const oneAnswer = (choices: Choice[]) => choices.length > 1 && choices.filter((c) => c.correct).length === 1;

function expectNoCue(name: string, questions: Choice[][]) {
  const s = scores(questions);
  expect(s.count, `${name}: too few questions to measure`).toBeGreaterThan(30);
  const percent = (x: number) => `${Math.round(100 * x)}%`;
  expect(s.longest, `${name}: always picking the longest option scores ${percent(s.longest)}, and guessing ${percent(s.guessing)}`).toBeLessThan(s.guessing + MARGIN);
  expect(s.shortest, `${name}: always picking the shortest option scores ${percent(s.shortest)}, and guessing ${percent(s.guessing)}`).toBeLessThan(s.guessing + MARGIN);
}

beforeAll(async () => {
  await loadLessonBodies(lessons.map((l) => l.id));
});

describe('the length of an option', () => {
  it('measures what the reader sees', () => {
    expect(visibleLength('**Bold** and `code`')).toBe('Bold and code'.length);
    expect(visibleLength('$\\frac{a}{b}$')).toBe(3);
    expect(scores([[{ text: 'long and right', correct: true }, { text: 'wrong', correct: false }]])).toEqual({ longest: 1, shortest: 0, guessing: 0.5, count: 1 });
  });

  it("doesn't give away the exam answers", () => {
    for (const e of exams) expectNoCue(`exam ${e.trackId}`, e.topics.flatMap((t) => t.questions.map((q) => q.choices)).filter(oneAnswer));
  });

  it("doesn't give away the answers to the problems", () => {
    expectNoCue('problems', problems.map((p) => p.choices).filter(oneAnswer));
  });

  it("doesn't give away the answers to the lesson quizzes", () => {
    for (const t of tracks) {
      const ids = new Set(t.modules.flatMap((m) => m.lessons.map((l) => l.id)));
      const questions = lessons.filter((l) => ids.has(l.id)).flatMap((l) => cachedLessonBody(l.id)!.questions.map((q) => q.choices));
      expectNoCue(`lessons in ${t.id}`, questions.filter(oneAnswer));
    }
  });
});
