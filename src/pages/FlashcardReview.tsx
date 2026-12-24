import { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ArrowLeft, RotateCcw } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { Mascot } from '@/components/Mascot';
import { ReportMistake } from '@/components/ReportMistake';
import { Button, Card, Kbd, ProgressBar } from '@/components/ui';
import { allCards, decks } from '@/content';
import { celebrate, playSound } from '@/lib/fx';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { dueCards, useProgress, type CardGrade } from '@/store/progress';

const GRADES: { grade: CardGrade; label: string; key: string; className: string }[] = [
  { grade: 'again', label: 'Again', key: '1', className: 'bg-rose-500 text-white hover:brightness-110' },
  { grade: 'hard', label: 'Hard', key: '2', className: 'bg-amber-500 text-white hover:brightness-110' },
  { grade: 'good', label: 'Good', key: '3', className: 'bg-emerald-500 text-white hover:brightness-110' },
  { grade: 'easy', label: 'Easy', key: '4', className: 'bg-sky-500 text-white hover:brightness-110' },
];

export function FlashcardReview() {
  const [params] = useSearchParams();
  const deckId = params.get('deck');
  const deck = deckId ? decks.find((d) => d.id === deckId) : undefined;
  const reviewCard = useProgress((s) => s.reviewCard);
  const [session] = useState(() => {
    const pool = deck ? deck.cards : allCards;
    const { due, fresh } = dueCards(useProgress.getState().cards, pool.map((c) => c.id));
    const rng = new Random();
    const ids = [...rng.shuffle(due), ...rng.shuffle(fresh).slice(0, Math.max(5, 20 - due.length))].slice(0, 20);
    return ids.map((id) => pool.find((c) => c.id === id)!).filter(Boolean);
  });
  const [i, setI] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [counts, setCounts] = useState<Record<CardGrade, number>>({ again: 0, hard: 0, good: 0, easy: 0 });
  const card = session[i];
  const done = i >= session.length;

  const grade = useMemo(
    () => (g: CardGrade) => {
      if (!card || !flipped) return;
      reviewCard(card.id, g);
      setCounts((c) => ({ ...c, [g]: c[g] + 1 }));
      playSound(g === 'again' ? 'wrong' : 'click');
      setFlipped(false);
      if (i + 1 >= session.length) {
        celebrate('small');
        playSound('complete');
      }
      setI(i + 1);
    },
    [card, flipped, i, reviewCard, session.length],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (done) return;
      if (e.key === ' ' || e.key === 'Enter') {
        e.preventDefault();
        setFlipped((f) => !f);
      }
      const g = GRADES.find((x) => x.key === e.key);
      if (g && flipped) grade(g.grade);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [flipped, grade, done]);

  return (
    <div className="mx-auto max-w-3xl">
      <Link to="/flashcards" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All decks
      </Link>
      <div className="mb-5 flex items-center gap-4">
        <h1 className="font-display text-3xl font-bold text-ink">{deck ? deck.title : 'Daily review'}</h1>
        <div className="flex-1">
          <ProgressBar value={session.length ? i / session.length : 1} />
        </div>
        <span className="text-sm font-semibold text-muted tabular">
          {Math.min(i, session.length)}/{session.length}
        </span>
      </div>

      {session.length === 0 ? (
        <Card className="flex items-center gap-6 p-8">
          <Mascot size={110} mood="sleepy" />
          <div>
            <div className="font-display text-2xl font-bold text-ink">All caught up!</div>
            <p className="text-muted">No cards are due right now. Come back tomorrow — or study another deck.</p>
          </div>
        </Card>
      ) : done ? (
        <Card className="flex flex-wrap items-center gap-6 p-8">
          <Mascot size={110} mood="cheer" />
          <div className="min-w-0 flex-1">
            <div className="font-display text-2xl font-bold text-ink">Session complete!</div>
            <p className="text-muted">
              {session.length} cards reviewed · {counts.good + counts.easy} remembered well · {counts.again} to revisit soon.
            </p>
          </div>
          <Link to="/flashcards">
            <Button variant="primary">
              <RotateCcw className="h-4 w-4" /> Back to decks
            </Button>
          </Link>
        </Card>
      ) : (
        <>
          <div className="flip-scene">
            <div className={cn('flip-card min-h-[320px] cursor-pointer', flipped && 'is-flipped')} onClick={() => setFlipped((f) => !f)}>
              <div className="flip-face card absolute inset-0 grid place-items-center p-6 text-center sm:p-10">
                <div>
                  <div className="mb-4 text-xs font-bold tracking-widest text-faint uppercase">Question</div>
                  <Markdown className="text-xl font-semibold [&_p]:text-ink">{card.front}</Markdown>
                  <div className="mt-6 text-sm text-faint">
                    <span className="keyboard-hint">Click or press <Kbd>Space</Kbd> to flip</span>
                    <span className="hidden pointer-coarse:inline">Tap to flip</span>
                  </div>
                </div>
              </div>
              <div className="flip-face flip-back card absolute inset-0 grid place-items-center overflow-auto p-6 text-center sm:p-10">
                <div>
                  <div className="mb-4 text-xs font-bold tracking-widest text-brand-ink uppercase">Answer</div>
                  <Markdown className="text-lg">{card.back}</Markdown>
                </div>
              </div>
            </div>
          </div>
          <div className={cn('mt-6 grid grid-cols-4 gap-2 transition-opacity sm:gap-3', flipped ? 'opacity-100' : 'pointer-events-none opacity-30')}>
            {GRADES.map((g) => (
              <button key={g.grade} type="button" onClick={() => grade(g.grade)} className={cn('rounded-2xl py-3 font-bold shadow-md transition-all active:scale-95', g.className)}>
                {g.label}
                <span className="keyboard-hint ml-2 rounded bg-white/25 px-1.5 text-xs">{g.key}</span>
              </button>
            ))}
          </div>
          <p className="mt-3 text-center text-xs text-faint">Again: back later today · Hard: a short interval · Good / Easy: progressively longer intervals.</p>
          <ReportMistake kind="Flashcard" title={card.front} id={card.id} className="mt-6" />
        </>
      )}
    </div>
  );
}
