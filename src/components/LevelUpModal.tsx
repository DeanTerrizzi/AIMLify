import { nextRank, rankFor } from '@/lib/levels';
import { useUI } from '@/store/ui';
import { Mascot } from './Mascot';
import { Button, Modal } from './ui';

export function LevelUpModal() {
  const level = useUI((s) => s.levelUp);
  const close = useUI((s) => s.closeLevelUp);
  if (level === null) return null;
  const rank = rankFor(level);
  const prevRank = rankFor(level - 1);
  const promoted = rank.title !== prevRank.title;
  const next = nextRank(level);
  return (
    <Modal open onClose={close} className="max-w-md text-center" labelledBy="levelup-title">
      <div className="flex justify-center">
        <Mascot size={120} mood="cheer" />
      </div>
      <div className="mt-2 text-xs font-bold tracking-[0.3em] text-brand-ink uppercase">Level up</div>
      <h2 id="levelup-title" className="mt-1 font-display text-5xl font-bold text-gradient">
        Level {level}
      </h2>
      {promoted ? (
        <p className="mt-3 text-ink-soft">
          You’ve been promoted to <b className="text-ink">{rank.emoji} {rank.title}</b>!
        </p>
      ) : (
        <p className="mt-3 text-ink-soft">
          Still a {rank.emoji} {rank.title} — and getting sharper every day.
        </p>
      )}
      {next && <p className="mt-1 text-sm text-muted">Next title: {next.emoji} {next.title} at level {next.level}.</p>}
      <Button variant="primary" size="lg" className="mt-6 w-full" onClick={close}>
        Keep going
      </Button>
    </Modal>
  );
}
