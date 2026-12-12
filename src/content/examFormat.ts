/**
 * Parsing one track exam file (the format is described in exams.ts). This part needs no lookups, so the
 * content plugin (content-plugin.mts) runs it at build time; exams.ts checks the track and module ids.
 */
import { checkMath, parseExercise, parseFrontmatter, parseQuiz, scanDirectives } from './parser.ts';
import type { CodeExercise, ContentIssue, Question } from './types.ts';

export interface ExamQuestion extends Question {
  topicId: string;
}

export interface ExamTopic {
  id: string;
  moduleId: string;
  title: string;
  questions: ExamQuestion[];
}

export interface ParsedExam {
  meta: Record<string, string>;
  intro: string;
  topics: ExamTopic[];
  coding: CodeExercise[];
  issues: ContentIssue[];
}

export function parseExamFile(path: string, raw: string): ParsedExam {
  const { meta, body } = parseFrontmatter(raw);
  const issues: ContentIssue[] = [];
  const ctx = { file: path, issues };
  const trackId = meta.track;
  checkMath(body, path, issues);
  const topics: ExamTopic[] = [];
  const coding: CodeExercise[] = [];
  const intro: string[] = [];
  for (const seg of scanDirectives(body)) {
    if (seg.kind === 'md') {
      intro.push(seg.text.trim());
      continue;
    }
    if (seg.name === 'topic') {
      const [id, moduleId, ...title] = seg.arg.split(/\s+/);
      if (!id || !moduleId) issues.push({ file: path, message: `Topic "${seg.arg}" (line ${seg.line}) needs an id and a module` });
      const questions = parseQuiz(seg.inner, `exam-${trackId}:${id}:`, 0, ctx).map((q) => ({ ...q, topicId: id }));
      topics.push({ id, moduleId, title: title.join(' ') || id, questions });
    } else if (seg.name === 'exercise') {
      coding.push(parseExercise(seg.inner, `exam-${trackId}:code${coding.length + 1}`, ctx));
    } else {
      issues.push({ file: path, message: `Unknown directive ":::${seg.name}" (line ${seg.line})` });
    }
  }
  return { meta, intro: intro.filter(Boolean).join('\n\n'), topics, coding, issues };
}
