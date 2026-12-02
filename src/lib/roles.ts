import type { ReadinessRoleId } from '@/content/projectFormat';

export type { ReadinessRoleId };

/** The five roles AIMLify measures readiness for (system design counts toward each of them). */
export const ROLES: { id: ReadinessRoleId; title: string; short: string; blurb: string }[] = [
  { id: 'ml-engineer', title: 'ML Engineer', short: 'ML Eng', blurb: 'Builds, trains, evaluates and ships models into products.' },
  { id: 'ai-engineer', title: 'AI Engineer', short: 'AI Eng', blurb: 'Builds products on LLMs: prompting, RAG, tools, agents and evaluations.' },
  { id: 'infra', title: 'Infrastructure', short: 'Infra', blurb: 'Makes training and inference fast, cheap and reliable at scale.' },
  { id: 'researcher', title: 'Research', short: 'Research', blurb: 'Invents and tests new methods; reads, replicates and writes papers.' },
  { id: 'data-scientist', title: 'Data Science', short: 'Data Sci', blurb: 'Turns data into decisions with statistics, experiments and models.' },
];

export const roleById = Object.fromEntries(ROLES.map((r) => [r.id, r])) as Record<ReadinessRoleId, (typeof ROLES)[number]>;

/** The onboarding answer "curious" has no target role; default to ML Engineer for readiness. */
export function readinessRoleFor(role: string | undefined): ReadinessRoleId {
  return ROLES.some((r) => r.id === role) ? (role as ReadinessRoleId) : 'ml-engineer';
}
