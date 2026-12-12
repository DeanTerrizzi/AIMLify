import { useState } from 'react';
import { Link } from 'react-router-dom';
import { CircleCheck, FlaskConical, Sparkles } from 'lucide-react';
import { Badge, PageHeader } from '@/components/ui';
import { Icon } from '@/content/icons';
import { newestAdded } from '@/content/releases';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { LAB_CATEGORIES, LABS, type LabCategory } from '@/widgets/registry';

const CAT_GRADIENT: Record<LabCategory, string> = {
  'Math & Statistics': 'from-emerald-400 to-teal-500',
  'Classic ML': 'from-sky-400 to-indigo-500',
  'Neural Networks': 'from-violet-500 to-fuchsia-500',
  'Vision & Multimodal': 'from-pink-400 to-rose-500',
  'Language & Generative': 'from-fuchsia-500 to-pink-500',
  'Recommenders & Graphs': 'from-lime-400 to-green-500',
  'Causal Inference': 'from-teal-400 to-cyan-600',
  'Data Systems': 'from-cyan-400 to-blue-600',
  'Systems & Scale': 'from-orange-400 to-rose-500',
  'Evaluation & Production': 'from-amber-400 to-orange-500',
  'Reinforcement Learning': 'from-cyan-400 to-blue-500',
  Coding: 'from-slate-500 to-slate-700',
};

const newestLab = newestAdded(LABS);

export function Labs() {
  const [cat, setCat] = useState<LabCategory | 'all'>('all');
  const visited = useProgress((s) => s.labs);
  const shown = LABS.filter((l) => cat === 'all' || l.category === cat);
  return (
    <div>
      <PageHeader
        eyebrow="Interactive labs"
        title="Train it, break it, fix it"
        subtitle="Models that train live, tokenizers, GPUs and diffusion you can poke, prod and break. Every lab comes with guided experiments: intuition you can’t get from a textbook."
        icon={<FlaskConical className="h-7 w-7" />}
        right={<Badge tone="brand">{Object.keys(visited).length}/{LABS.length} explored</Badge>}
      />
      <div className="mb-6 -mx-4 flex gap-2 overflow-x-auto px-4 pb-1 sm:mx-0 sm:flex-wrap sm:overflow-visible sm:px-0">
        {(['all', ...LAB_CATEGORIES] as const).map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => setCat(c)}
            className={cn('shrink-0 rounded-full border px-3 py-1.5 text-sm font-semibold whitespace-nowrap transition-all', cat === c ? 'border-transparent bg-brand-gradient text-white shadow-md shadow-brand/25' : 'border-line bg-surface text-muted hover:text-ink')}
          >
            {c === 'all' ? `All (${LABS.length})` : c}
          </button>
        ))}
      </div>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {shown.map((l) => (
          <Link key={l.id} to={`/labs/${l.id}`} className="card group overflow-hidden transition-all hover:-translate-y-1 hover:border-line-strong">
            <div className={cn('relative flex h-28 items-end bg-gradient-to-br p-4 text-white', CAT_GRADIENT[l.category])}>
              <div className="absolute -top-6 -right-6 h-28 w-28 rounded-full bg-white/15 transition-transform duration-500 group-hover:scale-125" />
              <div className="grid h-12 w-12 place-items-center rounded-2xl bg-white/20 backdrop-blur">
                <Icon name={l.icon} className="h-6 w-6" />
              </div>
              {visited[l.id] ? (
                <span className="absolute top-3 right-3 inline-flex items-center gap-1 rounded-full bg-white/25 px-2 py-0.5 text-xs font-semibold backdrop-blur">
                  <CircleCheck className="h-3.5 w-3.5" /> explored
                </span>
              ) : (
                newestLab &&
                l.added === newestLab && (
                  <span className="absolute top-3 right-3 inline-flex items-center gap-1 rounded-full bg-white/25 px-2 py-0.5 text-xs font-bold tracking-wide backdrop-blur">
                    <Sparkles className="h-3.5 w-3.5" /> NEW
                  </span>
                )
              )}
            </div>
            <div className="p-4">
              <div className="flex items-center justify-between gap-2">
                <div className="font-display text-lg font-bold text-ink">{l.title}</div>
                <Badge tone={l.level === 'Beginner' ? 'good' : l.level === 'Intermediate' ? 'info' : 'warn'}>{l.level}</Badge>
              </div>
              <p className="mt-1 text-sm text-muted">{l.description.replace(/\$[^$]*\$/g, '1/√N')}</p>
              <div className="mt-3 text-xs font-semibold text-faint">{l.category}</div>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
