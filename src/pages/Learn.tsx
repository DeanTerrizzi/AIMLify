import { Link } from 'react-router-dom';
import { ArrowRight, BookOpen, Clock, GraduationCap } from 'lucide-react';
import { Button, PageHeader, ProgressBar } from '@/components/ui';
import { Icon } from '@/content/icons';
import { contentStats, tracks } from '@/content';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

export function Learn() {
  const done = useProgress((s) => s.lessons);
  const totalMinutes = tracks.reduce((n, t) => n + t.modules.reduce((m, mod) => m + mod.lessons.reduce((k, l) => k + l.minutes, 0), 0), 0);
  return (
    <div>
      <PageHeader
        eyebrow="Curriculum"
        title="Your path into AI and ML"
        subtitle={`${contentStats.lessons} lessons across ${contentStats.modules} modules and ${tracks.length} tracks — from first principles to the research frontier. Roughly ${Math.round(totalMinutes / 60)} hours of focused study, plus labs and practice.`}
        icon={<GraduationCap className="h-7 w-7" />}
      />
      <div className="grid gap-6 md:grid-cols-2">
        {tracks.map((t, i) => {
          const ids = t.modules.flatMap((m) => m.lessons.map((l) => l.id));
          const completed = ids.filter((id) => done[id]).length;
          const frac = ids.length ? completed / ids.length : 0;
          const next = t.modules.flatMap((m) => m.lessons).find((l) => !done[l.id]);
          const minutes = t.modules.reduce((m, mod) => m + mod.lessons.reduce((k, l) => k + l.minutes, 0), 0);
          return (
            <div key={t.id} className="card group overflow-hidden transition-all hover:-translate-y-1 hover:border-line-strong">
              <div className={cn('relative h-36 overflow-hidden bg-gradient-to-br p-6 text-white', t.theme.gradient)}>
                <div className="absolute -top-6 -right-6 h-40 w-40 rounded-full bg-white/15 blur-sm transition-transform duration-700 group-hover:scale-110" />
                <div className="absolute right-10 bottom-4 h-14 w-14 rounded-full bg-white/10" />
                <div className="relative flex items-start justify-between">
                  <div>
                    <div className="text-xs font-bold tracking-widest uppercase opacity-90">
                      Track {i + 1} · {t.level}
                    </div>
                    <div className="mt-1 font-display text-3xl font-bold">{t.title}</div>
                    <div className="text-sm opacity-90">{t.tagline}</div>
                  </div>
                  <div className="grid h-14 w-14 place-items-center rounded-2xl bg-white/20 backdrop-blur">
                    <Icon name={t.icon} className="h-7 w-7" />
                  </div>
                </div>
              </div>
              <div className="p-6">
                <p className="text-sm text-muted">{t.description}</p>
                <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-xs font-semibold text-faint">
                  <span className="inline-flex items-center gap-1.5">
                    <BookOpen className="h-3.5 w-3.5" /> {t.modules.length} modules · {t.lessonCount} lessons
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5" /> ~{Math.round(minutes / 60)} hours
                  </span>
                </div>
                <div className="mt-4 flex flex-wrap gap-1.5">
                  {t.modules.map((m) => (
                    <span key={m.id} className="inline-flex items-center gap-1 rounded-full border border-line bg-surface-2 px-2.5 py-1 text-xs text-ink-soft">
                      <Icon name={m.icon} className="h-3 w-3" /> {m.title}
                    </span>
                  ))}
                </div>
                <div className="mt-5 flex items-center gap-4">
                  <div className="flex-1">
                    <ProgressBar value={frac} />
                    <div className="mt-1.5 text-xs text-muted tabular">
                      {completed} of {ids.length} complete
                    </div>
                  </div>
                  <Link to={`/learn/${t.id}`}>
                    <Button variant={completed ? 'secondary' : 'primary'}>
                      {completed === 0 ? 'Start' : next ? 'Continue' : 'Review'} <ArrowRight className="h-4 w-4" />
                    </Button>
                  </Link>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
