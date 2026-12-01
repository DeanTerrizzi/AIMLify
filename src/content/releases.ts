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
      { icon: 'Layers', text: 'Five tracks of interactive lessons, from the Input Layer to the Output Layer' },
      { icon: 'FlaskConical', text: 'Interactive labs: train networks, tokenizers, diffusion models and more, live' },
      { icon: 'Code', text: 'Real Python with NumPy, pandas and scikit-learn, plus PyTorch notebooks on Colab' },
      { icon: 'Briefcase', text: 'Interview drills: Napkin Math, Tensor Shapes, Training Run Doctor and mock interviews' },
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
