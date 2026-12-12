import type { Tolerance } from '@/lib/expr';

export type TrackId = 'input-layer' | 'hidden-layers' | 'the-forge' | 'attention-heads' | 'compute-graph' | 'latent-space' | 'output-layer' | 'backward-pass';

export interface TrackTheme {
  /** Tailwind gradient stops, e.g. "from-emerald-400 to-teal-500". */
  gradient: string;
  text: string;
  soft: string;
  ring: string;
  dot: string;
  hex: string;
}

export interface TrackMeta {
  id: TrackId;
  title: string;
  level: string;
  tagline: string;
  description: string;
  /** What a learner can do after the track (shown on the Path page). */
  outcome: string;
  icon: string;
  theme: TrackTheme;
}

export interface ModuleMeta {
  id: string;
  title: string;
  description: string;
  icon: string;
}

export interface Track extends TrackMeta {
  modules: Module[];
  lessonCount: number;
}

export interface Module extends ModuleMeta {
  trackId: TrackId;
  lessons: Lesson[];
  index: number;
}

export interface Choice {
  text: string;
  correct: boolean;
}

export interface Question {
  id: string;
  prompt: string;
  kind: 'single' | 'multi' | 'numeric';
  choices: Choice[];
  answer?: number;
  answerText?: string;
  tolerance?: Tolerance;
  explanation?: string;
  hint?: string;
}

export interface CodeExercise {
  id: string;
  title: string;
  /** Exercises run locally in Pyodide (Python in WebAssembly). */
  lang: 'python';
  prompt: string;
  starter: string;
  solution: string;
  tests: string;
  hint?: string;
}

export type CalloutVariant = 'tip' | 'note' | 'warning' | 'key' | 'interview' | 'example' | 'history' | 'formula';

export type Block =
  | { type: 'md'; text: string }
  | { type: 'quiz'; questions: Question[] }
  | { type: 'widget'; id: string; props: Record<string, unknown> }
  | { type: 'callout'; variant: CalloutVariant; title?: string; text: string }
  | { type: 'exercise'; exercise: CodeExercise }
  | { type: 'reveal'; title: string; text: string };

export interface Lesson {
  id: string;
  title: string;
  summary: string;
  minutes: number;
  xp: number;
  tags: string[];
  added: string;
  trackId: TrackId;
  moduleId: string;
  /** Position inside its module (0-based). */
  order: number;
  /** Position in the whole curriculum (0-based). */
  globalIndex: number;
  /** Quiz question ids, in order (`<lesson id>:q1`, …). The questions themselves are in the lesson body. */
  questionIds: string[];
  /** Coding exercise ids, in order. */
  exerciseIds: string[];
  headings: { id: string; text: string }[];
  /** Path of the Markdown file, relative to src/content (`./lessons/<track>/<module>/<file>.md`). */
  source: string;
}

/** A lesson's parsed content, loaded on demand (see `loadLessonBody`). */
export interface LessonBody {
  blocks: Block[];
  questions: Question[];
  exercises: CodeExercise[];
}

export type ProblemKind = 'numeric' | 'choice' | 'open' | 'code';

export interface Problem {
  id: string;
  title: string;
  topic: string;
  difficulty: 1 | 2 | 3 | 4;
  tags: string[];
  kind: ProblemKind;
  prompt: string;
  answer?: number;
  answerText?: string;
  tolerance?: Tolerance;
  choices: Choice[];
  hints: string[];
  solution: string;
  source?: string;
  xp: number;
  added: string;
  /** Present when kind === 'code'. */
  exercise?: CodeExercise;
  /** AI-assisted problems: the starter is an "AI assistant's" plausible but buggy draft to test and fix. */
  assisted?: boolean;
}

export interface Flashcard {
  id: string;
  deckId: string;
  front: string;
  back: string;
}

export interface Deck {
  id: string;
  title: string;
  description: string;
  icon: string;
  cards: Flashcard[];
}

export interface ContentIssue {
  file: string;
  message: string;
}
