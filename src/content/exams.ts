/**
 * Track exams. Each file in src/content/exams/ is one exam:
 *
 *   ---
 *   track: input-layer        the track it examines
 *   minutes: 45
 *   questions: 27             multiple-choice and numeric questions drawn per attempt
 *   coding: 1                 coding tasks drawn per attempt (0 for none)
 *   coding_points: 3          each coding task counts as this many questions
 *   pass: 70                  pass mark, in percent
 *   ---
 *   An introduction in Markdown.
 *
 *   :::topic <topic-id> <module-id> <Title words…>
 *   Q: …                      questions in the lesson quiz format (see parseQuiz)
 *   :::
 *
 *   :::exercise               coding tasks in the lesson exercise format (tests are hidden; the
 *   …                         reference solution is shown only in the review after the exam)
 *   :::
 */
import { moduleById, trackById } from './index';
import { checkMath, parseExercise, parseFrontmatter, parseQuiz, scanDirectives } from './parser';
import type { CodeExercise, ContentIssue, Question, TrackId } from './types';

export interface ExamQuestion extends Question {
  topicId: string;
}

export interface ExamTopic {
  id: string;
  moduleId: string;
  title: string;
  questions: ExamQuestion[];
}

export interface ExamDef {
  trackId: TrackId;
  title: string;
  intro: string;
  minutes: number;
  questionCount: number;
  codingCount: number;
  codingPoints: number;
  passPercent: number;
  topics: ExamTopic[];
  coding: CodeExercise[];
  source: string;
}

const sources = import.meta.glob('./exams/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

export const examIssues: ContentIssue[] = [];

function parseExam(path: string, raw: string): ExamDef | null {
  const { meta, body } = parseFrontmatter(raw);
  const ctx = { file: path, issues: examIssues };
  const trackId = meta.track as TrackId;
  if (!trackById[trackId]) {
    examIssues.push({ file: path, message: `Unknown track "${meta.track}"` });
    return null;
  }
  checkMath(body, path, examIssues);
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
      if (!id || !moduleById[moduleId]) examIssues.push({ file: path, message: `Topic "${seg.arg}" (line ${seg.line}) needs an id and a known module` });
      const questions = parseQuiz(seg.inner, `exam-${trackId}:${id}:`, 0, ctx).map((q) => ({ ...q, topicId: id }));
      topics.push({ id, moduleId, title: title.join(' ') || id, questions });
    } else if (seg.name === 'exercise') {
      coding.push(parseExercise(seg.inner, `exam-${trackId}:code${coding.length + 1}`, ctx));
    } else {
      examIssues.push({ file: path, message: `Unknown directive ":::${seg.name}" (line ${seg.line})` });
    }
  }
  const exam: ExamDef = {
    trackId,
    title: meta.title || `${trackById[trackId].title} exam`,
    intro: intro.filter(Boolean).join('\n\n'),
    minutes: Number(meta.minutes) || 45,
    questionCount: Number(meta.questions) || 30,
    codingCount: Number(meta.coding) || 0,
    codingPoints: Number(meta.coding_points) || 3,
    passPercent: Number(meta.pass) || 70,
    topics,
    coding,
    source: path,
  };
  const pool = topics.reduce((n, t) => n + t.questions.length, 0);
  if (pool < exam.questionCount * 2) examIssues.push({ file: path, message: `Only ${pool} questions for ${exam.questionCount} per attempt: retakes need a bank at least twice as large` });
  if (coding.length < exam.codingCount) examIssues.push({ file: path, message: `Needs at least ${exam.codingCount} coding tasks` });
  return exam;
}

export const exams: ExamDef[] = Object.entries(sources)
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([path, raw]) => parseExam(path, raw))
  .filter((e): e is ExamDef => e !== null);

export const examByTrack: Record<string, ExamDef> = Object.fromEntries(exams.map((e) => [e.trackId, e]));

export function examQuestionById(exam: ExamDef): Record<string, ExamQuestion> {
  return Object.fromEntries(exam.topics.flatMap((t) => t.questions).map((q) => [q.id, q]));
}
