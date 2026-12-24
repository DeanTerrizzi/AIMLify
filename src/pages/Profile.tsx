import { Trophy } from 'lucide-react';
import { Badge, Card, PageHeader, ProgressBar, ProgressRing, SectionTitle, Stat } from '@/components/ui';
import { ReadinessPanel } from '@/components/Readiness';
import { contentStats, problems } from '@/content';
import { ALL_RANKS, levelProgress, rankFor } from '@/lib/levels';
import { addDays, cn, dayKey } from '@/lib/util';
import { ACHIEVEMENTS, TIER_STYLE } from '@/store/achievements';
import { liveStreak, useProgress } from '@/store/progress';
import { LABS } from '@/widgets/registry';

export function Profile() {
  const s = useProgress();
  const lp = levelProgress(s.xp);
  const rank = rankFor(lp.level);
  const solved = Object.values(s.problems).filter((p) => p.status === 'solved').length;
  const unlocked = ACHIEVEMENTS.filter((a) => s.achievements[a.id]).length;

  // 20-week activity heatmap
  const today = dayKey();
  const weeks = 20;
  const start = addDays(today, -(weeks * 7 - 1) - new Date().getDay());
  const cells = Array.from({ length: weeks * 7 + new Date().getDay() + 1 }, (_, i) => addDays(start, i)).filter((d) => d <= today);
  const maxXp = Math.max(1, ...cells.map((d) => s.dailyXp[d] ?? 0));
  const shade = (v: number) => (v === 0 ? 'bg-surface-2 dark:bg-line/60' : v < maxXp * 0.25 ? 'bg-brand/30' : v < maxXp * 0.5 ? 'bg-brand/55' : v < maxXp * 0.75 ? 'bg-brand/80' : 'bg-brand-2');
  const columns: string[][] = [];
  cells.forEach((d, i) => {
    const c = Math.floor(i / 7);
    (columns[c] ??= []).push(d);
  });

  return (
    <div>
      <PageHeader eyebrow="Profile" title={`${s.profile.avatar} ${s.profile.name || 'Explorer'}`} subtitle={`Member since ${new Date(s.profile.createdAt).toLocaleDateString('en-US', { month: 'long', year: 'numeric' })}`} />

      <div className="grid gap-6 lg:grid-cols-[360px_minmax(0,1fr)]">
        <Card className="p-6 text-center">
          <ProgressRing value={lp.fraction} size={150} stroke={12}>
            <div>
              <div className="text-5xl">{s.profile.avatar}</div>
              <div className="mt-1 text-xs font-semibold text-muted">Level {lp.level}</div>
            </div>
          </ProgressRing>
          <div className="mt-4 font-display text-2xl font-bold text-ink">
            {rank.emoji} {rank.title}
          </div>
          <div className="text-sm text-muted tabular">
            {s.xp.toLocaleString()} XP · {lp.needed - lp.into} XP to level {lp.level + 1}
          </div>
          <div className="mt-6 space-y-1.5 text-left">
            {ALL_RANKS.map((r) => (
              <div key={r.title} className={cn('flex items-center gap-2 rounded-lg px-2 py-1 text-sm', lp.level >= r.level ? 'text-ink' : 'text-faint')}>
                <span className="w-6 text-center">{r.emoji}</span>
                <span className="flex-1">{r.title}</span>
                <span className="text-xs tabular">Lv {r.level}</span>
              </div>
            ))}
          </div>
        </Card>

        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Lessons completed" value={`${Object.keys(s.lessons).length}/${contentStats.lessons}`} />
            <Stat label="Problems solved" value={`${solved}/${problems.length}`} />
            <Stat label="Current streak" value={`${liveStreak(s.streak)} days`} sub={`best ${s.streak.best}`} />
            <Stat label="Labs explored" value={`${Object.keys(s.labs).length}/${LABS.length}`} />
            <Stat label="Coding exercises" value={Object.keys(s.exercises).length} />
            <Stat label="Flashcard reviews" value={s.cardReviews} />
            <Stat label="Best Napkin Math sprint" value={s.napkin.best.sprint ?? '—'} />
            <Stat label="Training Run Doctor" value={`${s.doctor.games} shifts`} sub={`best ${s.doctor.best}/8`} />
          </div>

          <ReadinessPanel />

          <Card className="p-6">
            <SectionTitle right={<span className="text-xs text-muted">last {weeks} weeks</span>}>Activity</SectionTitle>
            <div className="flex gap-1 overflow-x-auto pb-1">
              {columns.map((col, i) => (
                <div key={i} className="flex flex-col gap-1">
                  {col.map((d) => (
                    <div key={d} title={`${d}: ${s.dailyXp[d] ?? 0} XP`} className={cn('h-3.5 w-3.5 rounded-[4px]', shade(s.dailyXp[d] ?? 0), d === today && 'ring-2 ring-brand/60')} />
                  ))}
                </div>
              ))}
            </div>
          </Card>

          <Card className="p-6">
            <SectionTitle right={<Badge tone="brand"><Trophy className="h-3 w-3" /> {unlocked}/{ACHIEVEMENTS.length}</Badge>}>Achievements</SectionTitle>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {ACHIEVEMENTS.map((a) => {
                const got = Boolean(s.achievements[a.id]);
                const [cur, target] = a.progress?.(s) ?? [got ? 1 : 0, 1];
                const tier = TIER_STYLE[a.tier];
                return (
                  <div key={a.id} className={cn('flex items-center gap-3 rounded-2xl border p-3 transition-all', got ? cn('border-transparent bg-gradient-to-br ring-1', tier.bg, tier.ring) : 'border-line bg-surface-2/40')}>
                    <div className={cn('grid h-12 w-12 shrink-0 place-items-center rounded-2xl text-2xl', got ? 'bg-white/50 dark:bg-white/10' : 'bg-surface-2 grayscale opacity-50')}>{a.icon}</div>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-baseline gap-x-1.5">
                        <span className={cn('text-sm leading-snug font-bold break-words', got ? 'text-ink' : 'text-muted')}>{a.title}</span>
                        <span className="text-[10px] font-bold text-faint uppercase">{tier.label}</span>
                      </div>
                      <div className="text-xs leading-snug break-words text-muted">{a.description}</div>
                      {!got && target > 1 && <ProgressBar value={cur / target} className="mt-1.5 h-1" />}
                    </div>
                  </div>
                );
              })}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
