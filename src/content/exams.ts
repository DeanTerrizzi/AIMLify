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
import type { ExamQuestion, ExamTopic, ParsedExam } from './examFormat';
import { moduleById, trackById } from './index';
import type { CodeExercise, ContentIssue, TrackId } from './types';

export type { ExamQuestion, ExamTopic } from './examFormat';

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

/** Exams parsed at build time by the content plugin (see examFormat.ts); only the id checks happen here. */
const sources = import.meta.glob('./exams/*.md', { query: '?exam', import: 'default', eager: true }) as Record<string, ParsedExam>;

export const examIssues: ContentIssue[] = [];

function buildExam(path: string, parsed: ParsedExam): ExamDef | null {
  const { meta, topics, coding } = parsed;
  examIssues.push(...parsed.issues);
  const trackId = meta.track as TrackId;
  if (!trackById[trackId]) {
    examIssues.push({ file: path, message: `Unknown track "${meta.track}"` });
    return null;
  }
  for (const t of topics) if (t.moduleId && !moduleById[t.moduleId]) examIssues.push({ file: path, message: `Topic "${t.id}" names an unknown module "${t.moduleId}"` });
  const exam: ExamDef = {
    trackId,
    title: meta.title || `${trackById[trackId].title} exam`,
    intro: parsed.intro,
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
  .map(([path, parsed]) => buildExam(path, parsed))
  .filter((e): e is ExamDef => e !== null);

export const examByTrack: Record<string, ExamDef> = Object.fromEntries(exams.map((e) => [e.trackId, e]));

export function examQuestionById(exam: ExamDef): Record<string, ExamQuestion> {
  return Object.fromEntries(exam.topics.flatMap((t) => t.questions).map((q) => [q.id, q]));
}
