import { Link } from 'react-router-dom';
import { ArrowRight, Layers } from 'lucide-react';
import { Badge, Button, PageHeader, ProgressBar } from '@/components/ui';
import { Icon } from '@/content/icons';
import { allCards, decks } from '@/content';
import { dueCards, useProgress } from '@/store/progress';

export function Flashcards() {
  const cards = useProgress((s) => s.cards);
  const total = dueCards(cards, allCards.map((c) => c.id));
  return (
    <div>
      <PageHeader
        eyebrow="Spaced repetition"
        title="Flashcards"
        subtitle="Formulas, definitions and interview facts, scheduled so you review each card just before you would forget it. A few minutes a day builds durable memory."
        icon={<Layers className="h-7 w-7" />}
        right={
          <Link to="/flashcards/review">
            <Button variant="primary" size="lg">
              Review {total.due.length ? `${total.due.length} due` : 'now'} <ArrowRight className="h-5 w-5" />
            </Button>
          </Link>
        }
      />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {decks.map((d) => {
          const ids = d.cards.map((c) => c.id);
          const { due, fresh } = dueCards(cards, ids);
          const learned = ids.filter((id) => (cards[id]?.box ?? 0) >= 4).length;
          return (
            <div key={d.id} className="card flex flex-col p-5">
              <div className="flex items-start gap-3">
                <div className="grid h-11 w-11 shrink-0 place-items-center rounded-2xl bg-gradient-to-br from-emerald-400 to-teal-500 text-white">
                  <Icon name={d.icon} className="h-5 w-5" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="font-display text-lg font-bold text-ink">{d.title}</div>
                  <div className="text-sm text-muted">{d.description}</div>
                </div>
              </div>
              <div className="mt-4 flex flex-wrap gap-1.5">
                <Badge>{d.cards.length} cards</Badge>
                {due.length > 0 && <Badge tone="warn">{due.length} due</Badge>}
                {fresh.length > 0 && <Badge tone="info">{fresh.length} new</Badge>}
              </div>
              <div className="mt-4">
                <ProgressBar value={ids.length ? learned / ids.length : 0} barClassName="bg-gradient-to-r from-emerald-400 to-teal-500" />
                <div className="mt-1 text-xs text-muted">{learned} well learned</div>
              </div>
              <Link to={`/flashcards/review?deck=${d.id}`} className="mt-4">
                <Button variant="secondary" className="w-full">
                  Study this deck <ArrowRight className="h-4 w-4" />
                </Button>
              </Link>
            </div>
          );
        })}
      </div>
    </div>
  );
}
