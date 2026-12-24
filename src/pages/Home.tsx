import { Link } from 'react-router-dom';
import { ArrowRight, Brain, CircleCheck, Compass, Flame, FlaskConical, Layers, NotebookPen, Sparkles, Stethoscope, Trophy, Zap } from 'lucide-react';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { MiniColumns } from '@/components/charts';
import { Badge, Button, Card, DifficultyBadge, ProgressBar, ProgressRing, SectionTitle } from '@/components/ui';
import { ReadinessCard } from '@/components/Readiness';
import { ReminderOffer } from '@/components/Reminders';
import { ROLE_FOCUS } from '@/content/curriculum';
import { Icon } from '@/content/icons';
import { allCards, moduleById, problems, tracks } from '@/content';
import { levelProgress, rankFor } from '@/lib/levels';
import { addDays, cn, dayKey, greeting, hash } from '@/lib/util';
import { dueCards, liveStreak, upNext, useProgress } from '@/store/progress';
import { LABS } from '@/widgets/registry';

const TIPS = [
  'Before training a big model, make sure a small one can overfit a single batch. If it can’t, you have a bug, not a modelling problem.',
  'Split your data before you fit anything: scalers, encoders and feature selection fitted on all the data leak the test set into training.',
  'Accuracy is a trap on imbalanced data. Look at precision, recall and the confusion matrix.',
  'Check tensor shapes at every step. Most ML bugs are shape bugs that broadcasting quietly hides.',
  'A 7B model in bf16 needs 14 GB just for its weights: parameters × bytes per parameter.',
  'Training a transformer costs about 6 × parameters × tokens FLOPs. It is the most useful number in ML infrastructure.',
  'Your baseline should be embarrassingly simple. If logistic regression gets 90%, your deep net has to earn its keep.',
  'An eval set you tuned on 50 times is a training set. Keep a final test set you look at once.',
  'In RAG, measure retrieval separately from generation: if the right passage never arrives, no prompt can save the answer.',
];

export function Home() {
  const s = useProgress();
  const today = dayKey();
  const lp = levelProgress(s.xp);
  const rank = rankFor(lp.level);
  const streak = liveStreak(s.streak);
  const todayXp = s.dailyXp[today] ?? 0;

  const continueLesson = upNext(s);

  const unsolved = problems.filter((p) => s.problems[p.id]?.status !== 'solved');
  const pool = unsolved.length ? unsolved : problems;
  const daily = pool.length ? pool[hash(today) % pool.length] : undefined;
  const { due, fresh } = dueCards(s.cards, allCards.map((c) => c.id), today);

  const week = Array.from({ length: 7 }, (_, i) => {
    const d = addDays(today, i - 6);
    const day = new Date(`${d}T12:00:00`).toLocaleDateString('en-US', { weekday: 'short' });
    // Narrow charts use two-letter days; today stays highlighted.
    return { label: i === 6 ? 'Today' : day, short: day.slice(0, 2), value: s.dailyXp[d] ?? 0 };
  });

  const focus = ROLE_FOCUS[s.profile.role] ?? ROLE_FOCUS.curious;
  const focusModules = focus.modules.map((id) => moduleById[id]).filter(Boolean);
  const tip = TIPS[hash(today + 'tip') % TIPS.length];

  return (
    <div className="space-y-8">
      {/* Hero */}
      <div className="relative overflow-hidden rounded-[28px] border border-line bg-gradient-to-br from-indigo-700 via-blue-700 to-cyan-600 p-5 text-white shadow-2xl shadow-brand/20 sm:p-8">
        <div className="pointer-events-none absolute -top-24 -right-16 h-72 w-72 rounded-full bg-white/10 blur-2xl" />
        <div className="pointer-events-none absolute -bottom-28 left-1/3 h-72 w-72 rounded-full bg-cyan-300/20 blur-3xl" />
        <div className="relative flex flex-col gap-6 sm:flex-row sm:flex-wrap sm:items-center sm:gap-8">
          <div className="min-w-0 flex-1">
            <div className="text-sm font-semibold text-white/80">
              {greeting()}, {s.profile.name || 'explorer'} {s.profile.avatar}
            </div>
            <h1 className="mt-1 font-display text-3xl font-bold tracking-tight sm:text-4xl">{streak > 1 ? `${streak} days in a row — keep it up!` : 'Ready for today’s mission?'}</h1>
            <p className="mt-2 max-w-xl text-white/85">
              Level {lp.level} · {rank.emoji} {rank.title}. {lp.needed - lp.into} XP to level {lp.level + 1}.
            </p>
            <div className="mt-4 max-w-md">
              <div className="h-2.5 overflow-hidden rounded-full bg-white/25">
                <div className="h-full rounded-full bg-white transition-[width] duration-700" style={{ width: `${lp.fraction * 100}%` }} />
              </div>
            </div>
            {continueLesson && (
              <Link to={`/lesson/${continueLesson.id}`}>
                <Button size="lg" className="mt-6 border-transparent! bg-white! text-indigo-700! shadow-lg hover:bg-white/90!">
                  {s.lastLessonId || Object.keys(s.lessons).length ? 'Continue learning' : 'Start your first lesson'} <ArrowRight className="h-5 w-5" />
                </Button>
              </Link>
            )}
          </div>
          <div className="flex items-center gap-6">
            <div className="text-center">
              <ProgressRing value={todayXp / Math.max(1, s.profile.dailyGoal)} size={112} stroke={10} colors={['#ffffff', '#fde68a']} track="rgba(255,255,255,0.25)">
                <div>
                  <div className="font-display text-2xl font-bold">{todayXp}</div>
                  <div className="text-[11px] text-white/80">/ {s.profile.dailyGoal} XP</div>
                </div>
              </ProgressRing>
              <div className="mt-2 text-xs font-semibold text-white/85">Today’s goal</div>
            </div>
            <Mascot size={120} mood={todayXp >= s.profile.dailyGoal ? 'cheer' : 'happy'} className="hidden lg:block" />
          </div>
        </div>
      </div>

      <ReminderOffer />

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Continue */}
        <Card className="p-6 lg:col-span-2">
          <SectionTitle>Up next</SectionTitle>
          {continueLesson ? (
            <Link to={`/lesson/${continueLesson.id}`} className="group flex items-center gap-3 rounded-2xl border border-line bg-surface-2/50 p-3 transition-all hover:border-line-strong sm:gap-5 sm:p-4">
              <div className={cn('grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-gradient-to-br text-white shadow-lg sm:h-16 sm:w-16', tracks.find((t) => t.id === continueLesson.trackId)?.theme.gradient)}>
                <Icon name={moduleById[continueLesson.moduleId]?.icon ?? 'BookOpen'} className="h-6 w-6 sm:h-8 sm:w-8" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold text-muted">{moduleById[continueLesson.moduleId]?.title}</div>
                <div className="line-clamp-2 font-display text-lg leading-snug font-bold text-ink sm:text-xl">{continueLesson.title}</div>
                <div className="mt-0.5 line-clamp-2 text-sm text-muted sm:line-clamp-1">{continueLesson.summary}</div>
              </div>
              <div className="hidden text-right sm:block">
                <Badge tone="brand">+{continueLesson.xp} XP</Badge>
                <div className="mt-1 text-xs text-faint">{continueLesson.minutes} min</div>
              </div>
              <ArrowRight className="h-5 w-5 text-faint transition-transform group-hover:translate-x-1" />
            </Link>
          ) : (
            <div className="flex items-center gap-4 rounded-2xl border border-line p-4">
              <Trophy className="h-8 w-8 text-amber-500" />
              <div className="text-ink">You’ve completed every lesson. Legendary. New content arrives with each update!</div>
            </div>
          )}

          {!s.placement && Object.keys(s.lessons).length < 5 && (
            <Link to="/path" className="group mt-3 flex items-center gap-3 rounded-2xl border border-dashed border-line-strong px-4 py-3 text-sm transition-colors hover:border-brand/60">
              <Compass className="h-5 w-5 shrink-0 text-brand-ink" />
              <span className="min-w-0 flex-1 text-muted">
                <span className="font-semibold text-ink">Know some of this already?</span> A four-minute placement quiz suggests where to start.
              </span>
              <ArrowRight className="h-4 w-4 shrink-0 text-faint transition-transform group-hover:translate-x-1" />
            </Link>
          )}

          <div className="mt-6 grid grid-cols-2 gap-3 2xl:grid-cols-4">
            {tracks.map((t) => {
              const ids = t.modules.flatMap((m) => m.lessons.map((l) => l.id));
              const done = ids.filter((id) => s.lessons[id]).length;
              return (
                <Link key={t.id} to={`/learn/${t.id}`} className="rounded-2xl border border-line bg-surface p-3.5 transition-all hover:-translate-y-0.5 hover:border-line-strong">
                  <div className="flex items-center gap-2">
                    <div className={cn('grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-gradient-to-br text-white', t.theme.gradient)}>
                      <Icon name={t.icon} className="h-4 w-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-sm leading-tight font-bold break-words text-ink">{t.title}</div>
                      <div className="text-[11px] text-faint">{t.level}</div>
                    </div>
                  </div>
                  <ProgressBar value={ids.length ? done / ids.length : 0} className="mt-3 h-1.5" />
                  <div className="mt-1.5 text-[11px] text-muted tabular">
                    {done}/{ids.length} lessons
                  </div>
                </Link>
              );
            })}
          </div>
        </Card>

        {/* Daily challenge */}
        <Card className="relative overflow-hidden p-6">
          <div className="pointer-events-none absolute -top-10 -right-10 h-40 w-40 rounded-full bg-amber-400/15 blur-2xl" />
          <SectionTitle right={<Badge tone="warn"><Zap className="h-3 w-3" /> Daily</Badge>}>Daily challenge</SectionTitle>
          {daily ? (
            <>
              <div className="font-display text-lg font-bold text-ink">{daily.title}</div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                <DifficultyBadge level={daily.difficulty} />
                {daily.tags.slice(0, 2).map((t) => (
                  <Badge key={t}>{t}</Badge>
                ))}
              </div>
              <p className="mt-3 text-sm text-muted">A fresh problem every day. Solve it to keep your edge sharp.</p>
              <Link to={`/practice/${daily.id}`}>
                <Button variant="primary" className="mt-5 w-full">
                  {s.problems[daily.id]?.status === 'solved' ? (
                    <>
                      <CircleCheck className="h-4 w-4" /> Solved — review it
                    </>
                  ) : (
                    <>
                      Take the challenge <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </Button>
              </Link>
            </>
          ) : (
            <p className="text-sm text-muted">Problems coming soon.</p>
          )}
        </Card>
      </div>

      <ReadinessCard />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="p-6">
          <SectionTitle right={<span className="text-xs text-muted">XP per day</span>}>This week</SectionTitle>
          <MiniColumns data={week} height={140} />
          <div className="mt-4 flex items-center gap-2 text-sm text-muted">
            <Flame className="h-4 w-4 text-orange-500" /> Best streak: <b className="text-ink">{s.streak.best} days</b>
          </div>
        </Card>

        <Card className="p-6">
          <SectionTitle>Quick play</SectionTitle>
          <div className="grid gap-2.5">
            <QuickLink to="/interview/napkin-math" icon={<NotebookPen className="h-5 w-5" />} title="Napkin Math Sprint" sub={s.napkin.best.sprint !== undefined ? `Best 20-in-10 score: ${s.napkin.best.sprint}` : 'Estimate memory, FLOPs and cost. Go!'} color="from-sky-400 to-indigo-500" />
            <QuickLink to="/flashcards/review" icon={<Layers className="h-5 w-5" />} title="Review flashcards" sub={due.length ? `${due.length} cards due today` : `${fresh.length} new cards to learn`} color="from-emerald-400 to-teal-500" />
            <QuickLink to="/interview/training-doctor" icon={<Stethoscope className="h-5 w-5" />} title="Training Run Doctor" sub="Diagnose eight broken training runs." color="from-amber-400 to-orange-500" />
            <QuickLink to={`/labs/${LABS[hash(today + 'lab') % LABS.length].id}`} icon={<FlaskConical className="h-5 w-5" />} title="Lab of the day" sub={LABS[hash(today + 'lab') % LABS.length].title} color="from-fuchsia-500 to-violet-600" />
          </div>
        </Card>

        <Card className="p-6">
          <SectionTitle>Your focus: {focus.label}</SectionTitle>
          <p className="mb-4 text-sm text-muted">{focus.blurb}</p>
          <div className="space-y-2">
            {focusModules.map((m) => {
              const done = m.lessons.filter((l) => s.lessons[l.id]).length;
              const target = m.lessons[0];
              return (
                <Link key={m.id} to={target ? `/lesson/${(m.lessons.find((l) => !s.lessons[l.id]) ?? target).id}` : '/learn'} className="flex items-center gap-3 rounded-xl px-2 py-1.5 hover:bg-surface-2">
                  <Icon name={m.icon} className="h-4.5 w-4.5 text-brand-ink" />
                  <span className="min-w-0 flex-1 text-sm leading-snug font-semibold text-ink">{m.title}</span>
                  <span className="text-xs text-faint tabular">
                    {done}/{m.lessons.length}
                  </span>
                </Link>
              );
            })}
          </div>
        </Card>
      </div>

      <div className="flex items-center gap-4">
        <Mascot size={64} mood="think" />
        <SpeechBubble className="flex-1">
          <div className="flex items-start gap-2">
            <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-brand-ink" />
            <span>
              <b className="text-ink">Aimi’s tip:</b> {tip}
            </span>
          </div>
        </SpeechBubble>
        <Link to="/profile" className="hidden md:block">
          <Button variant="secondary">
            <Brain className="h-4 w-4" /> View my stats
          </Button>
        </Link>
      </div>
    </div>
  );
}

function QuickLink({ to, icon, title, sub, color }: { to: string; icon: React.ReactNode; title: string; sub: string; color: string }) {
  return (
    <Link to={to} className="group flex items-center gap-3 rounded-2xl border border-line bg-surface-2/40 p-3 transition-all hover:border-line-strong hover:bg-surface-2">
      <div className={cn('grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br text-white', color)}>{icon}</div>
      <div className="min-w-0 flex-1">
        <div className="text-sm font-bold text-ink">{title}</div>
        <div className="line-clamp-2 text-xs text-muted">{sub}</div>
      </div>
      <ArrowRight className="h-4 w-4 text-faint transition-transform group-hover:translate-x-0.5" />
    </Link>
  );
}
