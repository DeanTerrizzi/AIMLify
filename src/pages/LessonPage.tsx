import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, Clock, Code2, ListChecks, PartyPopper, Sparkles } from 'lucide-react';
import { Callout, Reveal } from '@/components/Callout';
import { CodeExercise } from '@/components/CodeExercise';
import { Markdown } from '@/components/Markdown';
import { Mascot } from '@/components/Mascot';
import { QuizBlock } from '@/components/Quiz';
import { Badge, Button } from '@/components/ui';
import { lessonById, moduleById, nextLesson, prevLesson, trackById } from '@/content';
import type { Block } from '@/content/types';
import { celebrate, playSound } from '@/lib/fx';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { WidgetHost } from '@/widgets';
import { NotFound } from './NotFound';

function BlockView({ block, qOffset }: { block: Block; qOffset: number }) {
  switch (block.type) {
    case 'md':
      return <Markdown>{block.text}</Markdown>;
    case 'quiz':
      return <QuizBlock questions={block.questions} startIndex={qOffset} />;
    case 'widget':
      return <WidgetHost id={block.id} props={block.props} />;
    case 'callout':
      return <Callout variant={block.variant} title={block.title} text={block.text} />;
    case 'exercise':
      return <CodeExercise exercise={block.exercise} />;
    case 'reveal':
      return <Reveal title={block.title} text={block.text} />;
  }
}

function useScrollProgress(ref: React.RefObject<HTMLElement | null>) {
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    const main = ref.current?.closest('main');
    if (!main) return;
    const onScroll = () => {
      const max = main.scrollHeight - main.clientHeight;
      setProgress(max > 0 ? main.scrollTop / max : 0);
    };
    onScroll();
    main.addEventListener('scroll', onScroll, { passive: true });
    return () => main.removeEventListener('scroll', onScroll);
  }, [ref]);
  return progress;
}

export function LessonPage() {
  const { lessonId } = useParams();
  const lesson = lessonId ? lessonById[lessonId] : undefined;
  const navigate = useNavigate();
  const rootRef = useRef<HTMLDivElement>(null);
  const progress = useScrollProgress(rootRef);
  const quiz = useProgress((s) => s.quiz);
  const record = useProgress((s) => (lessonId ? s.lessons[lessonId] : undefined));
  const completeLesson = useProgress((s) => s.completeLesson);
  const setLastLesson = useProgress((s) => s.setLastLesson);
  const [justCompleted, setJustCompleted] = useState(false);

  useEffect(() => {
    if (lesson) setLastLesson(lesson.id);
    setJustCompleted(false);
  }, [lesson, setLastLesson]);

  if (!lesson) return <NotFound />;
  const mod = moduleById[lesson.moduleId];
  const track = trackById[lesson.trackId];
  const next = nextLesson(lesson.id);
  const prev = prevLesson(lesson.id);
  const resolved = lesson.questions.filter((q) => quiz[q.id]?.correct || quiz[q.id]?.revealed).length;
  const firstTry = lesson.questions.filter((q) => quiz[q.id]?.firstTry).length;
  const canComplete = resolved === lesson.questions.length;

  let qOffset = 0;
  const offsets = lesson.blocks.map((b) => {
    const o = qOffset;
    if (b.type === 'quiz') qOffset += b.questions.length;
    return o;
  });

  const complete = () => {
    if (completeLesson(lesson.id)) {
      playSound('complete');
      celebrate('big');
      setJustCompleted(true);
    }
  };

  return (
    <div ref={rootRef}>
      <div className="fixed top-0 right-0 left-[252px] z-40 h-1">
        <div className={cn('h-full bg-gradient-to-r transition-[width] duration-150', track.theme.gradient)} style={{ width: `${progress * 100}%` }} />
      </div>

      <div className="grid gap-10 xl:grid-cols-[minmax(0,1fr)_230px]">
        <article className="mx-auto w-full max-w-[800px] min-w-0">
          <div className="mb-6 flex flex-wrap items-center gap-2 text-sm text-muted">
            <Link to="/learn" className="hover:text-ink">
              Learn
            </Link>
            <span className="text-faint">/</span>
            <Link to={`/learn/${track.id}`} className={cn('font-semibold hover:underline', track.theme.text)}>
              {track.title}
            </Link>
            <span className="text-faint">/</span>
            <span>{mod.title}</span>
          </div>

          <h1 className="font-display text-[2.6rem] leading-[1.1] font-bold tracking-tight text-ink">{lesson.title}</h1>
          {lesson.summary && <p className="mt-3 text-lg text-muted">{lesson.summary}</p>}
          <div className="mt-5 mb-10 flex flex-wrap items-center gap-2">
            <Badge>
              <Clock className="h-3 w-3" /> {lesson.minutes} min
            </Badge>
            <Badge tone="brand">
              <Sparkles className="h-3 w-3" /> {lesson.xp} XP
            </Badge>
            {lesson.questions.length > 0 && (
              <Badge>
                <ListChecks className="h-3 w-3" /> {lesson.questions.length} questions
              </Badge>
            )}
            {lesson.exercises.length > 0 && (
              <Badge tone="info">
                <Code2 className="h-3 w-3" /> {lesson.exercises.length} coding {lesson.exercises.length === 1 ? 'exercise' : 'exercises'}
              </Badge>
            )}
            {record && (
              <Badge tone="good">
                <CircleCheck className="h-3 w-3" /> Completed
              </Badge>
            )}
          </div>

          {lesson.blocks.map((b, i) => (
            <BlockView key={i} block={b} qOffset={offsets[i]} />
          ))}

          {/* Completion */}
          <div className={cn('mt-14 overflow-hidden rounded-3xl border p-6', record ? 'border-emerald-400/40 bg-emerald-500/[0.06]' : 'border-line bg-surface')}>
            {record ? (
              <div className="flex flex-wrap items-center gap-5">
                <Mascot size={88} mood="cheer" />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 font-display text-2xl font-bold text-ink">
                    {justCompleted && <PartyPopper className="h-6 w-6 text-amber-500" />} {justCompleted ? 'Lesson complete!' : 'You’ve completed this lesson'}
                  </div>
                  <div className="text-muted">
                    {record.total > 0 ? `Quiz score: ${record.score}/${record.total} on the first try.` : 'Nice work.'} {justCompleted && `+${lesson.xp} XP`}
                  </div>
                </div>
                {next && (
                  <Button variant="primary" size="lg" onClick={() => navigate(`/lesson/${next.id}`)}>
                    Next: {next.title.length > 28 ? `${next.title.slice(0, 26)}…` : next.title} <ArrowRight className="h-5 w-5" />
                  </Button>
                )}
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-5">
                <Mascot size={80} mood={canComplete ? 'happy' : 'think'} />
                <div className="min-w-0 flex-1">
                  <div className="font-display text-xl font-bold text-ink">{canComplete ? 'Ready to lock it in?' : 'Almost there'}</div>
                  <div className="text-muted">
                    {canComplete
                      ? `You answered ${firstTry}/${lesson.questions.length} correctly on the first try.`
                      : `Work through the questions above to finish (${resolved}/${lesson.questions.length} done).`}
                  </div>
                </div>
                <Button variant="primary" size="lg" onClick={complete} disabled={!canComplete}>
                  <CircleCheck className="h-5 w-5" /> Complete lesson (+{lesson.xp} XP)
                </Button>
              </div>
            )}
          </div>

          <div className="mt-6 flex items-center justify-between gap-4">
            {prev ? (
              <Link to={`/lesson/${prev.id}`} className="inline-flex min-w-0 items-center gap-2 text-sm font-semibold text-muted hover:text-ink">
                <ArrowLeft className="h-4 w-4 shrink-0" /> <span className="truncate">{prev.title}</span>
              </Link>
            ) : (
              <span />
            )}
            {next && (
              <Link to={`/lesson/${next.id}`} className="inline-flex min-w-0 items-center gap-2 text-sm font-semibold text-muted hover:text-ink">
                <span className="truncate">{next.title}</span> <ArrowRight className="h-4 w-4 shrink-0" />
              </Link>
            )}
          </div>
        </article>

        <aside className="hidden xl:block">
          <div className="sticky top-6 space-y-4">
            {lesson.headings.length > 0 && (
              <div className="rounded-2xl border border-line bg-surface p-4">
                <div className="mb-2 text-xs font-bold tracking-wider text-faint uppercase">In this lesson</div>
                <nav className="space-y-1">
                  {lesson.headings.map((h) => (
                    <button
                      key={h.id}
                      type="button"
                      onClick={() => document.getElementById(h.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                      className="block w-full truncate rounded-lg px-2 py-1 text-left text-sm text-muted hover:bg-surface-2 hover:text-ink"
                    >
                      {h.text}
                    </button>
                  ))}
                </nav>
              </div>
            )}
            <div className="rounded-2xl border border-line bg-surface p-4">
              <div className="mb-2 text-xs font-bold tracking-wider text-faint uppercase">{mod.title}</div>
              <div className="space-y-1">
                {mod.lessons.map((l) => (
                  <Link key={l.id} to={`/lesson/${l.id}`} className={cn('flex items-center gap-2 rounded-lg px-2 py-1 text-sm', l.id === lesson.id ? 'bg-surface-2 font-semibold text-ink' : 'text-muted hover:text-ink')}>
                    <LessonDot id={l.id} /> <span className="truncate">{l.title}</span>
                  </Link>
                ))}
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

function LessonDot({ id }: { id: string }) {
  const done = useProgress((s) => Boolean(s.lessons[id]));
  return <span className={cn('h-2 w-2 shrink-0 rounded-full', done ? 'bg-emerald-500' : 'bg-line-strong')} />;
}
