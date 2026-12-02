import { Link } from 'react-router-dom';
import { ArrowRight, CircleCheck, Clock, GraduationCap, Timer } from 'lucide-react';
import { Badge, Card, PageHeader, ProgressBar } from '@/components/ui';
import { trackById } from '@/content';
import { exams } from '@/content/exams';
import { Icon } from '@/content/icons';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useExamSession } from '@/store/examSession';

export function formatClock(ms: number): string {
  const s = Math.max(0, Math.ceil(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function Exams() {
  const records = useProgress((s) => s.exams);
  const session = useExamSession((s) => s.session);
  const passed = exams.filter((e) => records[e.trackId]?.passedAt).length;
  return (
    <div>
      <PageHeader
        eyebrow="Proof of skill"
        title="Track exams"
        subtitle="One timed exam per track, drawn from a bank written just for exams, so retakes bring fresh questions. Pass at 70% to prove you've got it, and see exactly which topics to review if you haven't yet."
        icon={<GraduationCap className="h-7 w-7" />}
        right={
          <Badge tone="brand">
            {passed}/{exams.length} passed
          </Badge>
        }
      />
      {session?.status === 'active' && (
        <Link to={`/exams/${session.trackId}`} className="mb-6 flex items-center gap-3 rounded-2xl border border-amber-400/40 bg-amber-500/[0.08] p-4">
          <Timer className="h-5 w-5 text-amber-500" />
          <span className="min-w-0 flex-1 text-sm">
            <b className="text-ink">{trackById[session.trackId]?.title} exam in progress</b>
            <span className="text-muted"> · {formatClock(session.deadline - Date.now())} left</span>
          </span>
          <span className="inline-flex items-center gap-1 text-sm font-semibold text-brand-ink">
            Resume <ArrowRight className="h-4 w-4" />
          </span>
        </Link>
      )}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {exams.map((exam) => {
          const track = trackById[exam.trackId];
          const rec = records[exam.trackId];
          const bank = exam.topics.reduce((n, t) => n + t.questions.length, 0);
          return (
            <Link key={exam.trackId} to={`/exams/${exam.trackId}`} className="card group flex flex-col overflow-hidden transition-all hover:-translate-y-1 hover:border-line-strong">
              <div className={cn('relative flex h-28 items-end bg-gradient-to-br p-4 text-white', track.theme.gradient)}>
                <div className="absolute -top-6 -right-6 h-28 w-28 rounded-full bg-white/15 transition-transform duration-500 group-hover:scale-125" />
                <div className="grid h-12 w-12 place-items-center rounded-2xl bg-white/20 backdrop-blur">
                  <Icon name={track.icon} className="h-6 w-6" />
                </div>
                {rec?.passedAt && (
                  <span className="absolute top-3 right-3 inline-flex items-center gap-1 rounded-full bg-white/25 px-2 py-0.5 text-xs font-semibold backdrop-blur">
                    <CircleCheck className="h-3.5 w-3.5" /> passed
                  </span>
                )}
              </div>
              <div className="flex flex-1 flex-col p-4">
                <div className="text-xs font-bold tracking-wide text-faint uppercase">{track.level}</div>
                <div className="font-display text-lg font-bold text-ink">{exam.title}</div>
                <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
                  <span className="inline-flex items-center gap-1">
                    <Clock className="h-3.5 w-3.5" /> {exam.minutes} min
                  </span>
                  <span>
                    {exam.questionCount} questions{exam.codingCount ? ` + ${exam.codingCount} coding task` : ''}
                  </span>
                  <span>{bank}-question bank</span>
                </div>
                <div className="mt-auto pt-4">
                  <ProgressBar value={(rec?.best ?? 0) / 100} barClassName={rec?.passedAt ? 'bg-emerald-500' : undefined} />
                  <div className="mt-1.5 flex justify-between text-xs text-faint">
                    <span>{rec ? `Best ${rec.best}% · ${rec.attempts.length} attempt${rec.attempts.length === 1 ? '' : 's'}` : 'Not attempted yet'}</span>
                    <span>Pass {exam.passPercent}%</span>
                  </div>
                </div>
              </div>
            </Link>
          );
        })}
      </div>
      <Card className="mt-8 p-5 text-sm text-muted">
        Exams test understanding, not memory: most questions ask you to reason, estimate or compare, and every one is explained afterwards. They measure what you know in AIMLify; employers will run their own interviews, and the Output Layer exam helps you prepare for those.
      </Card>
    </div>
  );
}
