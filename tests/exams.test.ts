import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { tracks } from '../src/content';
import { KATEX_MACROS_PLAIN } from './katex-macros';
import { examByTrack, examIssues, exams } from '../src/content/exams';
import { allocate, buildPaper, isAnswerCorrect, markPaper } from '../src/lib/exams';

describe('exam content', () => {
  it('parses without issues', () => {
    expect(examIssues).toEqual([]);
  });

  it('has one exam per track', () => {
    expect(exams.map((e) => e.trackId).sort()).toEqual(tracks.map((t) => t.id).sort());
  });

  it('has a topic for every module of its track', () => {
    for (const e of exams) {
      const track = tracks.find((t) => t.id === e.trackId)!;
      const covered = new Set(e.topics.map((t) => t.moduleId));
      expect(track.modules.map((m) => m.id).filter((id) => !covered.has(id)), e.trackId).toEqual([]);
    }
  });

  it('has a bank at least twice the paper size, and enough coding tasks', () => {
    for (const e of exams) {
      const bank = e.topics.reduce((n, t) => n + t.questions.length, 0);
      expect(bank, e.trackId).toBeGreaterThanOrEqual(2 * e.questionCount);
      expect(e.coding.length, e.trackId).toBeGreaterThanOrEqual(e.codingCount);
      expect(e.coding.length === 0 || e.coding.length >= 3, `${e.trackId}: 3+ coding tasks so retakes vary`).toBe(true);
    }
  });

  it('explains every question, with exactly one right answer for single-choice ones', () => {
    for (const e of exams) {
      const ids = new Set<string>();
      for (const t of e.topics) {
        expect(t.questions.length, `${e.trackId}/${t.id}`).toBeGreaterThanOrEqual(5);
        for (const q of t.questions) {
          expect(ids.has(q.id), q.id).toBe(false);
          ids.add(q.id);
          expect(q.explanation, q.id).toBeTruthy();
          if (q.kind === 'single') expect(q.choices.filter((c) => c.correct).length, q.id).toBe(1);
          if (q.kind !== 'numeric') expect(q.choices.length, q.id).toBeGreaterThanOrEqual(3);
          if (q.kind === 'numeric') expect(Number.isFinite(q.answer), q.id).toBe(true);
        }
      }
    }
  });
});

/** Inline and display maths outside code, as the lesson content test extracts it. */
function mathIn(md: string): string[] {
  const text = md.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '').replace(/\\\$/g, '');
  const out: string[] = [];
  const rest = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, m: string) => {
    out.push(m);
    return ' ';
  });
  for (const m of rest.matchAll(/\$([^$\n]+?)\$/g)) out.push(m[1]);
  return out;
}

describe('exam maths', () => {
  it('compiles every expression with KaTeX', () => {
    for (const e of exams) {
      const texts = [e.intro, ...e.coding.map((c) => c.prompt), ...e.topics.flatMap((t) => t.questions.flatMap((q) => [q.prompt, q.explanation ?? '', ...q.choices.map((c) => c.text)]))];
      for (const text of texts) {
        for (const expr of mathIn(text)) {
          expect(() => katex.renderToString(expr, { throwOnError: true, strict: 'ignore', macros: { ...KATEX_MACROS_PLAIN } }), `${e.trackId}: ${expr}`).not.toThrow();
        }
      }
    }
  });
});

describe('exam papers', () => {
  it('allocates questions in proportion, at least one per topic, summing to the paper size', () => {
    expect(allocate([10, 10, 10], 6)).toEqual([2, 2, 2]);
    expect(allocate([20, 5, 5], 6).reduce((a, b) => a + b, 0)).toBe(6);
    expect(allocate([20, 5, 5], 6).every((n) => n >= 1)).toBe(true);
    expect(allocate([3, 1], 10)).toEqual([3, 1]);
    for (const e of exams) {
      const alloc = allocate(
        e.topics.map((t) => t.questions.length),
        e.questionCount,
      );
      expect(alloc.reduce((a, b) => a + b, 0), e.trackId).toBe(e.questionCount);
      expect(Math.min(...alloc), e.trackId).toBeGreaterThanOrEqual(1);
    }
  });

  it('draws the right number of distinct questions and prefers unseen ones', () => {
    const exam = examByTrack['input-layer'];
    const first = buildPaper(exam, new Set(), 'seed-a');
    expect(first.questions).toHaveLength(exam.questionCount);
    expect(new Set(first.questions.map((q) => q.id)).size).toBe(exam.questionCount);
    expect(first.coding).toHaveLength(exam.codingCount);
    const seen = new Set([...first.questions.map((q) => q.id), ...first.coding.map((c) => c.id)]);
    const second = buildPaper(exam, seen, 'seed-b');
    const repeats = second.questions.filter((q) => seen.has(q.id)).length;
    expect(repeats).toBe(0);
    expect(seen.has(second.coding[0].id)).toBe(false);
  });

  it('marks papers, including coding tasks and per-topic scores', () => {
    const exam = examByTrack['hidden-layers'];
    const paper = buildPaper(exam, new Set(), 'mark');
    const perfect: Record<string, { selected?: number[]; numeric?: string }> = {};
    for (const q of paper.questions) {
      perfect[q.id] = q.kind === 'numeric' ? { numeric: q.answerText } : { selected: q.choices.map((c, i) => (c.correct ? i : -1)).filter((i) => i >= 0) };
      expect(isAnswerCorrect(q, perfect[q.id]), q.id).toBe(true);
    }
    const full = markPaper(exam, paper, perfect, { [paper.coding[0].id]: true });
    expect(full.score).toBe(100);
    expect(full.passed).toBe(true);
    expect(full.total).toBe(exam.questionCount + exam.codingCount * exam.codingPoints);
    const noCode = markPaper(exam, paper, perfect, {});
    expect(noCode.score).toBe(90);
    expect(noCode.byTopic.coding).toEqual([0, exam.codingPoints]);
    const blank = markPaper(exam, paper, {}, {});
    expect(blank.score).toBe(0);
    expect(blank.passed).toBe(false);
  });
});
