/**
 * Readiness scores: how much of what each role needs you've shown in AIMLify, from 0 to 100.
 *
 * Five parts, weighted the same for every role: knowledge (lessons and quiz accuracy) 30, practice
 * problems 20, exams 20, portfolio projects 20 and interview practice 10. What changes between roles is
 * *which* modules, problem topics, exams and projects count, and how much. System design counts towards
 * every role. It's a measure of what the app can see, never a promise of a job.
 */
import { moduleById, modules, problems } from '@/content';
import { examByTrack } from '@/content/exams';
import { projectById } from '@/content/projects';
import type { ProgressData } from '@/store/progress';
import type { ReadinessRoleId } from './roles';

type Weights = Record<string, number>;

export interface RoleSpec {
  modules: Weights;
  topics: Weights;
  exams: Weights;
  projects: Weights;
  /** Mock-interview flavours that count fully ("mixed" sessions count three-quarters). */
  mock: string[];
}

export const ROLE_SPECS: Record<ReadinessRoleId, RoleSpec> = {
  'ml-engineer': {
    modules: {
      'il-python': 1, 'il-linear-algebra': 0.5, 'il-calculus': 0.5, 'il-probability': 0.5, 'il-statistics': 0.5, 'il-toolkit': 1,
      'hl-supervised': 1, 'hl-evaluation': 1.5, 'hl-classic': 1, 'hl-unsupervised': 0.5, 'hl-neural-nets': 1, 'hl-deep-learning': 1,
      'fg-framework': 1, 'fg-data': 1, 'fg-training': 0.5, 'fg-inference': 0.5, 'fg-mlops': 1.5, 'fg-system-design': 1.5, 'fg-llm-apps': 0.5,
      'ol-interviews': 1, 'ol-breaking-in': 0.5, 'ol-edge': 0.5,
    },
    topics: { 'ml-fundamentals': 1.5, evaluation: 1.5, coding: 1.5, algorithms: 1, 'deep-learning': 1, mlops: 1, 'system-design': 1, data: 0.5, probability: 0.5, napkin: 0.5 },
    exams: { 'input-layer': 1, 'hidden-layers': 1.5, 'the-forge': 1.5, 'output-layer': 1 },
    projects: { minigrad: 1, 'ship-it': 1.5, 'ask-the-docs': 0.5, 'tiny-gpt': 0.5 },
    mock: ['ml-engineer', 'system-design'],
  },
  'ai-engineer': {
    modules: {
      'il-welcome': 0.5, 'il-python': 1, 'il-probability': 0.5, 'il-toolkit': 0.5, 'hl-evaluation': 1, 'hl-deep-learning': 1,
      'fg-llm-apps': 2, 'fg-data': 1, 'fg-inference': 1, 'fg-mlops': 1, 'fg-system-design': 1.5,
      'ls-transformers': 1, 'ls-generative': 0.5, 'ls-post-training': 1, 'ol-interviews': 1, 'ol-edge': 0.5,
    },
    topics: { 'ai-engineering': 2, llms: 1.5, evaluation: 1, 'system-design': 1, coding: 1, mlops: 0.5, napkin: 0.5 },
    exams: { 'the-forge': 2, 'hidden-layers': 1, 'latent-space': 0.5, 'output-layer': 1 },
    projects: { 'ask-the-docs': 2, 'ship-it': 1, 'tiny-gpt': 0.5 },
    mock: ['ai-engineer', 'system-design'],
  },
  infra: {
    modules: {
      'il-python': 1, 'il-linear-algebra': 0.5, 'il-toolkit': 1, 'hl-neural-nets': 1, 'hl-deep-learning': 0.5,
      'fg-framework': 1.5, 'fg-training': 2, 'fg-inference': 2, 'fg-mlops': 1.5, 'fg-system-design': 1.5, 'ls-transformers': 1, 'ol-interviews': 1,
    },
    topics: { napkin: 2, 'system-design': 1.5, coding: 1, algorithms: 1, mlops: 1, 'deep-learning': 0.5, llms: 0.5 },
    exams: { 'the-forge': 2, 'hidden-layers': 1, 'input-layer': 0.5, 'output-layer': 1 },
    projects: { minigrad: 1.5, 'ship-it': 1.5, 'tiny-gpt': 0.5 },
    mock: ['infra', 'system-design'],
  },
  researcher: {
    modules: {
      'il-linear-algebra': 1, 'il-calculus': 1, 'il-probability': 1, 'il-statistics': 1, 'hl-supervised': 0.5, 'hl-neural-nets': 1, 'hl-deep-learning': 1,
      'fg-framework': 1, 'fg-training': 0.5, 'fg-system-design': 0.5,
      'ls-theory': 1.5, 'ls-probabilistic': 1, 'ls-transformers': 1.5, 'ls-generative': 1, 'ls-rl': 1, 'ls-post-training': 1, 'ls-interpretability': 1, 'ls-research': 1.5,
      'ol-interviews': 0.5,
    },
    topics: { math: 1.5, probability: 1.5, 'deep-learning': 1.5, llms: 1, generative: 1, rl: 1, 'ml-fundamentals': 1, coding: 0.5, 'system-design': 0.5 },
    exams: { 'latent-space': 2, 'hidden-layers': 1, 'input-layer': 1, 'output-layer': 0.5 },
    projects: { 'tiny-gpt': 2, minigrad: 1.5 },
    mock: ['researcher', 'system-design'],
  },
  'data-scientist': {
    modules: {
      'il-python': 1, 'il-probability': 1.5, 'il-statistics': 2, 'il-toolkit': 1.5, 'hl-supervised': 1.5, 'hl-evaluation': 1.5, 'hl-classic': 1.5, 'hl-unsupervised': 1,
      'fg-data': 1, 'fg-mlops': 0.5, 'fg-system-design': 0.5, 'ls-probabilistic': 0.5, 'ol-interviews': 1, 'ol-edge': 0.5,
    },
    topics: { probability: 2, data: 1.5, evaluation: 1.5, 'ml-fundamentals': 1.5, coding: 0.5, 'system-design': 0.5 },
    exams: { 'input-layer': 1.5, 'hidden-layers': 1.5, 'the-forge': 0.5, 'output-layer': 1 },
    projects: { 'ship-it': 1.5, 'ask-the-docs': 1 },
    mock: ['data-scientist', 'system-design'],
  },
};

export const PARTS = [
  { id: 'knowledge', label: 'Knowledge', weight: 30, blurb: 'Lessons finished, and how well you did on their quizzes' },
  { id: 'practice', label: 'Practice', weight: 20, blurb: 'Practice problems solved; harder ones count more' },
  { id: 'exams', label: 'Exams', weight: 20, blurb: 'Your best scores on the track exams' },
  { id: 'projects', label: 'Projects', weight: 20, blurb: 'Portfolio projects finished' },
  { id: 'interviews', label: 'Interviews', weight: 10, blurb: 'Mock interviews and interview drills' },
] as const;

export type PartId = (typeof PARTS)[number]['id'];

export interface NextStep {
  part: PartId;
  title: string;
  to: string;
  /** Points of readiness this could add, roughly. */
  gain: number;
}

export interface Readiness {
  role: ReadinessRoleId;
  score: number;
  level: string;
  parts: Record<PartId, number>;
  next: NextStep[];
}

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

function weighted(weights: Weights, value: (id: string) => number): number {
  let total = 0;
  let sum = 0;
  for (const [id, w] of Object.entries(weights)) {
    total += w;
    sum += w * value(id);
  }
  return total ? sum / total : 0;
}

export function moduleScore(s: ProgressData, moduleId: string): number {
  const mod = moduleById[moduleId];
  if (!mod || !mod.lessons.length) return 0;
  const done = mod.lessons.filter((l) => s.lessons[l.id]);
  if (!done.length) return 0;
  const accuracy = done.reduce((a, l) => a + (s.lessons[l.id].total ? s.lessons[l.id].score / s.lessons[l.id].total : 1), 0) / done.length;
  return (done.length / mod.lessons.length) * (0.6 + 0.4 * accuracy);
}

const topicPoints = new Map<string, number>();
for (const p of problems) topicPoints.set(p.topic, (topicPoints.get(p.topic) ?? 0) + p.difficulty);

export function topicScore(s: ProgressData, topic: string): number {
  const available = topicPoints.get(topic) ?? 0;
  if (!available) return 0;
  const earned = problems.filter((p) => p.topic === topic && s.problems[p.id]?.status === 'solved').reduce((a, p) => a + p.difficulty, 0);
  // Solving half the topic's difficulty-weighted problems counts as full marks.
  return clamp01(earned / (0.5 * available));
}

export function examScore(s: ProgressData, trackId: string): number {
  // 90% or better is full marks.
  return clamp01((s.exams[trackId]?.best ?? 0) / 90);
}

export function projectScore(s: ProgressData, projectId: string): number {
  const project = projectById[projectId];
  const rec = s.projects[projectId];
  if (!project || !rec) return 0;
  if (rec.completedAt) return 1;
  return 0.7 * (Object.keys(rec.steps).filter((id) => project.steps.some((st) => st.id === id)).length / project.steps.length);
}

function mockScore(s: ProgressData, spec: RoleSpec): number {
  let best = 0;
  for (const h of s.mock.history) {
    if (!h.total) continue;
    const factor = h.role && spec.mock.includes(h.role) ? 1 : !h.role || h.role === 'mixed' ? 0.75 : 0;
    best = Math.max(best, (h.score / h.total) * factor);
  }
  return best;
}

function drillScore(s: ProgressData): number {
  const parts = [(s.napkin.best.sprint ?? 0) / 14, s.doctor.best / 8, s.drills.gauntlet.bestStreak / 15, s.drills.shapes.best / 15];
  return parts.reduce((a, x) => a + clamp01(x), 0) / parts.length;
}

export function levelFor(score: number): string {
  if (score >= 80) return 'Interview-ready';
  if (score >= 60) return 'Getting interview-ready';
  if (score >= 40) return 'Making real progress';
  if (score >= 20) return 'Building foundations';
  return 'Just getting started';
}

export function readinessFor(s: ProgressData, role: ReadinessRoleId): Readiness {
  const spec = ROLE_SPECS[role];
  const parts: Record<PartId, number> = {
    knowledge: weighted(spec.modules, (id) => moduleScore(s, id)),
    practice: weighted(spec.topics, (id) => topicScore(s, id)),
    exams: weighted(spec.exams, (id) => examScore(s, id)),
    projects: weighted(spec.projects, (id) => projectScore(s, id)),
    interviews: 0.7 * mockScore(s, spec) + 0.3 * drillScore(s),
  };
  const score = Math.round(PARTS.reduce((a, p) => a + p.weight * parts[p.id], 0));
  return { role, score, level: levelFor(score), parts, next: nextSteps(s, spec) };
}

/** The three actions that would add the most readiness, one per kind of work. */
function nextSteps(s: ProgressData, spec: RoleSpec): NextStep[] {
  const candidates: NextStep[] = [];
  const share = (weights: Weights, id: string) => weights[id] / Object.values(weights).reduce((a, b) => a + b, 0);

  for (const id of Object.keys(spec.modules)) {
    const mod = moduleById[id];
    const lesson = mod?.lessons.find((l) => !s.lessons[l.id]);
    if (!mod || !lesson) continue;
    candidates.push({ part: 'knowledge', title: `Continue ${mod.title}: “${lesson.title}”`, to: `/lesson/${lesson.id}`, gain: 30 * share(spec.modules, id) * (1 - moduleScore(s, id)) });
  }
  for (const id of Object.keys(spec.topics)) {
    if (topicScore(s, id) >= 1) continue;
    candidates.push({ part: 'practice', title: `Solve ${topicTitle(id)} problems`, to: `/practice?topic=${id}`, gain: 20 * share(spec.topics, id) * (1 - topicScore(s, id)) });
  }
  for (const id of Object.keys(spec.exams)) {
    const exam = examByTrack[id];
    if (!exam || examScore(s, id) >= 1) continue;
    candidates.push({ part: 'exams', title: s.exams[id] ? `Retake the ${exam.title} (best so far ${s.exams[id].best}%)` : `Take the ${exam.title}`, to: `/exams/${id}`, gain: 20 * share(spec.exams, id) * (1 - examScore(s, id)) });
  }
  for (const id of Object.keys(spec.projects)) {
    const project = projectById[id];
    if (!project || projectScore(s, id) >= 1) continue;
    const blocked = project.requires && !s.projects[project.requires]?.completedAt ? projectById[project.requires] : undefined;
    const target = blocked ?? project;
    candidates.push({ part: 'projects', title: `${s.projects[target.id] ? 'Continue' : 'Start'} the ${target.title} project`, to: `/projects/${target.id}`, gain: 20 * share(spec.projects, id) * (1 - projectScore(s, id)) });
  }
  const mock = mockScore(s, spec);
  if (mock < 1) candidates.push({ part: 'interviews', title: 'Do a timed mock interview for this role', to: `/interview/mock?role=${spec.mock[0]}`, gain: 10 * 0.7 * (1 - mock) });

  const picked: NextStep[] = [];
  for (const c of candidates.sort((a, b) => b.gain - a.gain)) {
    if (picked.length < 3 && !picked.some((p) => p.part === c.part)) picked.push({ ...c, gain: Math.round(c.gain * 10) / 10 });
  }
  return picked;
}

const TOPIC_TITLES: Record<string, string> = {
  probability: 'probability & statistics', math: 'linear algebra & calculus', 'ml-fundamentals': 'ML fundamentals', evaluation: 'metrics & evaluation',
  'deep-learning': 'deep learning', llms: 'transformers & LLM', 'ai-engineering': 'LLM apps & agents', generative: 'generative-model', rl: 'reinforcement learning',
  'system-design': 'ML system design', napkin: 'napkin-math', coding: 'ML coding', algorithms: 'algorithms', data: 'data & SQL', mlops: 'MLOps',
};

function topicTitle(id: string): string {
  return TOPIC_TITLES[id] ?? id;
}

/** Every module and problem topic a role spec mentions must exist (checked by tests). */
export function unknownSpecReferences(): string[] {
  const out: string[] = [];
  const topics = new Set(problems.map((p) => p.topic));
  const known = new Set(modules.map((m) => m.id));
  for (const [role, spec] of Object.entries(ROLE_SPECS)) {
    for (const id of Object.keys(spec.modules)) if (!known.has(id)) out.push(`${role}: module ${id}`);
    for (const id of Object.keys(spec.topics)) if (!topics.has(id)) out.push(`${role}: topic ${id}`);
    for (const id of Object.keys(spec.exams)) if (!examByTrack[id]) out.push(`${role}: exam ${id}`);
    for (const id of Object.keys(spec.projects)) if (!projectById[id]) out.push(`${role}: project ${id}`);
  }
  return out;
}
