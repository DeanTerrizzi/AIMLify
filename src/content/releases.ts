import type { Role } from '@/store/progress';

/**
 * Highlights shown once, in a short card, after the app updates to a release. Add an entry for every
 * feature release (x.y.0); bug-fix releases without one get a quiet "Updated" notice instead. The full
 * notes live in changelog.md (the What's new page).
 */
export interface ReleaseHighlights {
  version: string;
  name: string;
  summary: string;
  /** Three or four short lines, each with an icon name from content/icons. */
  highlights: { icon: string; text: string }[];
  /** Where "Show me" goes, by the learner's chosen role (falls back to `default`). */
  start: Partial<Record<Role, string>> & { default: string };
}

export const RELEASES: ReleaseHighlights[] = [
  {
    version: '0.1.0',
    name: 'First Epoch 🌱',
    summary: 'The first release of AIMLify: five tracks from your first line of NumPy to transformers, GPUs and research.',
    highlights: [
      { icon: 'Layers', text: '116 lessons in five tracks, from the Input Layer to the Output Layer' },
      { icon: 'FlaskConical', text: '42 labs: train networks, tokenizers, diffusion models and more, live' },
      { icon: 'Code', text: '123 Python exercises with scikit-learn, plus real PyTorch on Colab' },
      { icon: 'Briefcase', text: '175 problems, 184 flashcards and interview drills for every ML role' },
    ],
    start: {
      default: '/lesson/what-is-ml',
      'ml-engineer': '/lesson/tensors-autograd',
      'ai-engineer': '/lesson/rag',
      infra: '/lesson/gpu-fundamentals',
      researcher: '/lesson/transformer-architecture',
      'data-scientist': '/lesson/classification-metrics',
    },
  },
  {
    version: '0.2.0',
    name: 'Proof of Skill 🛠️',
    summary: 'Show what you can do: build portfolio projects you can put on GitHub, sit a timed exam for each track, and see how ready you are for five roles.',
    highlights: [
      { icon: 'GitBranch', text: '4 portfolio projects in 26 tested steps, each exported as a GitHub-ready repo' },
      { icon: 'GraduationCap', text: '5 timed track exams with 301 questions and 12 coding tasks' },
      { icon: 'Gauge', text: 'Readiness scores for five roles, with your best next steps on Home' },
      { icon: 'Trophy', text: '9 new achievements for projects, exams and readiness' },
    ],
    start: {
      default: '/projects',
      'ml-engineer': '/projects/minigrad',
      'ai-engineer': '/projects/ask-the-docs',
      infra: '/projects/ship-it',
      researcher: '/projects/minigrad',
      'data-scientist': '/projects/ship-it',
    },
  },
  {
    version: '0.5.0',
    name: 'Convergence 🎓',
    summary: 'From zero to PhD: three new tracks take you from your first line of maths and code to specialist topics, ML systems and doctoral-level theory and research.',
    highlights: [
      { icon: 'Layers', text: '173 new lessons in 8 tracks, from Maths from Zero to a PhD qualifying exam' },
      { icon: 'FlaskConical', text: '34 new labs, from LSM-trees and all-reduce to sparse autoencoders' },
      { icon: 'GitBranch', text: '10 new projects: agents, recommenders, FlashAttention, 6 paper replications and your first paper' },
      { icon: 'Briefcase', text: '273 new problems, interview loops, timed coding rounds and a 454-term glossary' },
    ],
    start: {
      default: '/path',
      'ml-engineer': '/projects/recommender',
      'ai-engineer': '/projects/agent-harness',
      infra: '/learn/compute-graph',
      researcher: '/learn/backward-pass',
      'data-scientist': '/learn/attention-heads',
    },
  },
  {
    version: '0.6.0',
    name: 'Validation 🔍',
    summary: 'Everything in AIMLify has been checked again, most exercises work without a connection, and there are four new labs to play with.',
    highlights: [
      { icon: 'ShieldCheck', text: 'Every lesson, problem and exam checked again, and a link to report anything that’s still wrong' },
      { icon: 'Code', text: 'Python and NumPy are now part of the app, so most exercises work offline' },
      { icon: 'FlaskConical', text: '4 new labs: matching images to text, Bayesian networks, best of N, and catching an untrusted model' },
      { icon: 'Repeat', text: 'Combine progress from two devices, and get study reminders on your phone' },
    ],
    start: {
      default: '/labs/image-text',
      'ml-engineer': '/labs/image-text',
      'ai-engineer': '/labs/test-time',
      infra: '/labs/test-time',
      researcher: '/labs/ai-control',
      'data-scientist': '/labs/bayes-net',
    },
  },
];

/** Compare dotted version numbers: negative if a < b, 0 if equal, positive if a > b. */
export function compareVersions(a: string, b: string): number {
  const pa = a.split('.').map((n) => parseInt(n, 10) || 0);
  const pb = b.split('.').map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (d !== 0) return d;
  }
  return 0;
}

export type WhatsNewStep = { kind: 'none' } | { kind: 'remember' } | { kind: 'toast' } | { kind: 'card'; release: ReleaseHighlights };

/**
 * What to show on launch, given the last version the learner saw. First launches and downgrades are
 * only remembered (everything is new to a new learner). After an update, show the newest highlights
 * released since the last version seen, even if bug-fix releases came after them; if there are none,
 * just mention the update.
 */
export function whatsNewStep(lastSeen: string | null, current: string, releases: ReleaseHighlights[] = RELEASES): WhatsNewStep {
  if (lastSeen === current) return { kind: 'none' };
  if (lastSeen === null || compareVersions(current, lastSeen) < 0) return { kind: 'remember' };
  const candidates = releases.filter((r) => compareVersions(r.version, lastSeen) > 0 && compareVersions(r.version, current) <= 0);
  if (!candidates.length) return { kind: 'toast' };
  const release = candidates.reduce((a, b) => (compareVersions(a.version, b.version) >= 0 ? a : b));
  return { kind: 'card', release };
}

/**
 * The newest `added` version among items, used for NEW badges. Returns null when everything dates from
 * the first release, so the original content is never flagged.
 */
export function newestAdded(items: ReadonlyArray<{ added?: string }>): string | null {
  let newest: string | null = null;
  for (const it of items) if (it.added && (newest === null || compareVersions(it.added, newest) > 0)) newest = it.added;
  return newest && compareVersions(newest, '0.1.0') > 0 ? newest : null;
}
