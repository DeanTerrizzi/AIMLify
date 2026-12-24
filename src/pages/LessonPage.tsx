import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, Clock, Code2, FileText, ListChecks, PartyPopper, Sparkles } from 'lucide-react';
import { Callout, Reveal } from '@/components/Callout';
import { CodeExercise } from '@/components/CodeExercise';
import { DidNotLoad } from '@/components/ErrorBoundary';
import { GoDeeper } from '@/components/GoDeeper';
import { LessonNotes } from '@/components/LessonNotes';
import { Markdown } from '@/components/Markdown';
import { Mascot } from '@/components/Mascot';
import { QuizBlock } from '@/components/Quiz';
import { ReportMistake } from '@/components/ReportMistake';
import { Badge, Button } from '@/components/ui';
import { lessonById, moduleById, nextLesson, prevLesson, trackById } from '@/content';
import { readingsFor } from '@/content/readings';
import type { Block } from '@/content/types';
import { prefetchLessonBody, useLessonBody } from '@/content/useLessonBody';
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

/**
 * Holds the lesson's place while its content loads. Loads are usually too quick to notice, so the
 * skeleton only fades in if the wait passes a fifth of a second; the space is reserved either way so the
 * completion card below doesn't jump.
 */
function LessonLoading({ failed }: { failed: boolean }) {
  const [show, setShow] = useState(false);
  useEffect(() => {
    const t = window.setTimeout(() => setShow(true), 200);
    return () => window.clearTimeout(t);
  }, []);
  if (failed) return <DidNotLoad what="lesson" />;
  return (
    <div className={cn('min-h-[70vh] space-y-3 transition-opacity duration-300', show ? 'opacity-100' : 'opacity-0')} aria-busy="true" aria-label="Loading lesson">
      {[92, 100, 84, 96, 60].map((w, i) => (
        <div key={i} className="h-4 animate-pulse rounded-full bg-surface-2" style={{ width: `${w}%` }} />
      ))}
      <div className="h-48 animate-pulse rounded-3xl bg-surface-2" />
      {[100, 88, 72].map((w, i) => (
        <div key={i} className="h-4 animate-pulse rounded-full bg-surface-2" style={{ width: `${w}%` }} />
      ))}
    </div>
  );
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
  const { body, error } = useLessonBody(lesson?.id);

  useEffect(() => {
    if (lesson) setLastLesson(lesson.id);
    setJustCompleted(false);
  }, [lesson, setLastLesson]);

  // Once this lesson is on screen, quietly load the next one so "Next" opens instantly.
  useEffect(() => {
    const upcoming = body && lessonId ? nextLesson(lessonId) : undefined;
    if (!upcoming) return;
    const t = window.setTimeout(() => prefetchLessonBody(upcoming.id), 1000);
    return () => window.clearTimeout(t);
  }, [body, lessonId]);

  if (!lesson) return <NotFound />;
  const mod = moduleById[lesson.moduleId];
  const track = trackById[lesson.trackId];
  const next = nextLesson(lesson.id);
  const prev = prevLesson(lesson.id);
  const questionCount = lesson.questionIds.length;
  const exerciseCount = lesson.exerciseIds.length;
  const resolved = lesson.questionIds.filter((q) => quiz[q]?.correct || quiz[q]?.revealed).length;
  const firstTry = lesson.questionIds.filter((q) => quiz[q]?.firstTry).length;
  const canComplete = Boolean(body) && resolved === questionCount;

  let qOffset = 0;
  const offsets = (body?.blocks ?? []).map((b) => {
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

          <h1 className="font-display text-[1.75rem] leading-[1.15] font-bold tracking-tight break-words text-ink sm:text-[2.6rem] sm:leading-[1.1]">{lesson.title}</h1>
          {lesson.summary && <p className="mt-3 text-lg text-muted">{lesson.summary}</p>}
          <div className="mt-5 mb-10 flex flex-wrap items-center gap-2">
            <Badge>
              <Clock className="h-3 w-3" /> {lesson.minutes} min
            </Badge>
            <Badge tone="brand">
              <Sparkles className="h-3 w-3" /> {lesson.xp} XP
            </Badge>
            {questionCount > 0 && (
              <Badge>
                <ListChecks className="h-3 w-3" /> {questionCount} {questionCount === 1 ? 'question' : 'questions'}
              </Badge>
            )}
            {exerciseCount > 0 && (
              <Badge tone="info">
                <Code2 className="h-3 w-3" /> {exerciseCount} coding {exerciseCount === 1 ? 'exercise' : 'exercises'}
              </Badge>
            )}
            {record && (
              <Badge tone="good">
                <CircleCheck className="h-3 w-3" /> Completed
              </Badge>
            )}
          </div>

          {/* Keyed by lesson so moving to the next lesson remounts every block: an exercise in the same
              slot must not inherit (and then save over) the previous lesson's code. */}
          {body ? body.blocks.map((b, i) => <BlockView key={`${lesson.id}:${i}`} block={b} qOffset={offsets[i]} />) : <LessonLoading failed={Boolean(error)} />}

          <LessonNotes lessonId={lesson.id} />

          {/* Completion */}
          <div className={cn('mt-8 overflow-hidden rounded-3xl border p-6', record ? 'border-emerald-400/40 bg-emerald-500/[0.06]' : 'border-line bg-surface')}>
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
                  <Button variant="primary" size="lg" className="h-auto! min-h-12 w-full py-2.5 sm:w-auto" onClick={() => navigate(`/lesson/${next.id}`)}>
                    {/* Phones wrap the full title; wider screens keep the button to one line. */}
                    <span className="sm:hidden">Next: {next.title}</span>
                    <span className="hidden sm:inline">Next: {next.title.length > 28 ? `${next.title.slice(0, 26)}…` : next.title}</span>
                    <ArrowRight className="h-5 w-5 shrink-0" />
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
                      ? `You answered ${firstTry}/${questionCount} correctly on the first try.`
                      : `Work through the questions above to finish (${resolved}/${questionCount} done).`}
                  </div>
                </div>
                <Button variant="primary" size="lg" className="h-auto! min-h-12 w-full py-2.5 sm:w-auto" onClick={complete} disabled={!canComplete}>
                  <CircleCheck className="h-5 w-5" /> Complete lesson (+{lesson.xp} XP)
                </Button>
              </div>
            )}
          </div>

          <div className="mt-6 flex items-center justify-between gap-4">
            {prev ? (
              <Link to={`/lesson/${prev.id}`} className="inline-flex min-w-0 flex-1 items-center gap-2 text-sm font-semibold text-muted hover:text-ink">
                <ArrowLeft className="h-4 w-4 shrink-0" /> <span className="line-clamp-2 min-w-0 break-words">{prev.title}</span>
              </Link>
            ) : (
              <span className="flex-1" />
            )}
            {next && (
              <Link to={`/lesson/${next.id}`} className="inline-flex min-w-0 flex-1 items-center justify-end gap-2 text-right text-sm font-semibold text-muted hover:text-ink">
                <span className="line-clamp-2 min-w-0 break-words">{next.title}</span> <ArrowRight className="h-4 w-4 shrink-0" />
              </Link>
            )}
          </div>

          <GoDeeper readings={readingsFor(mod.id)} title={`Go deeper: ${mod.title}`} className="mt-8" />
          <ReportMistake kind="Lesson" title={lesson.title} id={lesson.id} className="mt-8" />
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
              <Link to={`/cheatsheet/${mod.id}`} className="mt-3 flex items-center gap-2 rounded-lg px-2 py-1 text-sm font-semibold text-brand-ink hover:bg-surface-2">
                <FileText className="h-4 w-4" /> Module cheat sheet
              </Link>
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
