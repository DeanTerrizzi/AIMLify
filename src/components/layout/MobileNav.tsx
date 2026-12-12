import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { BookOpen, Briefcase, Flame, FlaskConical, FolderGit2, GraduationCap, House, Layers, LayoutGrid, Library, Route, Search, Settings, Sparkles, Target, Trophy, X, type LucideIcon } from 'lucide-react';
import { Mascot } from '@/components/Mascot';
import { ProgressRing } from '@/components/ui';
import { levelProgress } from '@/lib/levels';
import { cn } from '@/lib/util';
import { liveStreak, useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';

/** Top bar on phones and portrait tablets (below the `lg` breakpoint, where the sidebar takes over). */
export function MobileHeader() {
  const xp = useProgress((s) => s.xp);
  const streak = useProgress((s) => s.streak);
  const avatar = useProgress((s) => s.profile.avatar);
  const lp = levelProgress(xp);
  const days = liveStreak(streak);
  return (
    <header className="relative z-30 flex items-center gap-2 border-b border-line bg-bg-soft/85 px-4 pb-2.5 backdrop-blur-xl lg:hidden" style={{ paddingTop: 'max(var(--safe-area-inset-top, env(safe-area-inset-top)), 10px)' }}>
      <Link to="/" className="flex min-w-0 items-center gap-2" aria-label="AIMLify home">
        <Mascot size={30} float={false} />
        <span className="truncate font-display text-lg leading-none font-bold tracking-tight text-ink">AIMLify</span>
      </Link>
      <div className="ml-auto flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => useUI.getState().setSearchOpen(true)}
          className="grid h-10 w-10 place-items-center rounded-xl text-muted transition-colors hover:bg-surface hover:text-ink"
          aria-label="Search"
        >
          <Search className="h-5 w-5" />
        </button>
        <Link to="/profile" className="flex items-center gap-1 rounded-xl px-2 py-1.5 text-sm font-bold text-ink tabular" aria-label={`${days}-day streak`}>
          <Flame className={cn('h-4 w-4', days > 0 ? 'text-orange-500' : 'text-faint')} fill={days > 0 ? 'currentColor' : 'none'} />
          {days}
        </Link>
        <Link to="/profile" aria-label="Profile">
          <ProgressRing value={lp.fraction} size={38} stroke={4}>
            <span className="text-base">{avatar}</span>
          </ProgressRing>
        </Link>
      </div>
    </header>
  );
}

const TABS: { to: string; label: string; icon: LucideIcon; end?: boolean }[] = [
  { to: '/', label: 'Home', icon: House, end: true },
  { to: '/learn', label: 'Learn', icon: BookOpen },
  { to: '/practice', label: 'Practice', icon: Target },
  { to: '/interview', label: 'Prep', icon: Briefcase },
];

const MORE: { to: string; label: string; icon: LucideIcon; blurb: string }[] = [
  { to: '/path', label: 'Your Path', icon: Route, blurb: 'From zero to PhD, and where to start' },
  { to: '/projects', label: 'Projects', icon: FolderGit2, blurb: 'Portfolio projects you export to GitHub' },
  { to: '/exams', label: 'Exams', icon: GraduationCap, blurb: 'Timed track exams with fresh questions' },
  { to: '/labs', label: 'Labs', icon: FlaskConical, blurb: 'Interactive simulations' },
  { to: '/flashcards', label: 'Flashcards', icon: Layers, blurb: 'Spaced-repetition review' },
  { to: '/library', label: 'Library', icon: Library, blurb: 'Glossary, notes, cheat sheets, books' },
  { to: '/profile', label: 'Profile & Badges', icon: Trophy, blurb: 'Your progress and achievements' },
  { to: '/settings', label: 'Settings', icon: Settings, blurb: 'Theme, sound and your data' },
  { to: '/whats-new', label: "What's new", icon: Sparkles, blurb: 'Latest release notes' },
];

/** Bottom tab bar on phones and portrait tablets. */
/** True while a text field or code editor has focus, i.e. while the on-screen keyboard is likely up. */
function useTyping(): boolean {
  const [typing, setTyping] = useState(false);
  useEffect(() => {
    if (!window.matchMedia?.('(pointer: coarse)').matches) return;
    const editable = (el: EventTarget | null) => el instanceof HTMLElement && (el.isContentEditable || el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && !['checkbox', 'radio', 'range', 'button'].includes((el as HTMLInputElement).type)));
    const onIn = (e: FocusEvent) => setTyping(editable(e.target));
    // Focus moves after focusout fires, so check the new active element on the next tick.
    const onOut = () => window.setTimeout(() => setTyping(editable(document.activeElement)), 0);
    document.addEventListener('focusin', onIn);
    document.addEventListener('focusout', onOut);
    return () => {
      document.removeEventListener('focusin', onIn);
      document.removeEventListener('focusout', onOut);
    };
  }, []);
  return typing;
}

export function BottomNav() {
  const [moreOpen, setMoreOpen] = useState(false);
  const location = useLocation();
  const moreActive = MORE.some((m) => location.pathname.startsWith(m.to));
  const typing = useTyping();

  useEffect(() => setMoreOpen(false), [location.pathname]);

  return (
    <>
      <nav className={cn('relative z-30 grid-cols-5 border-t border-line bg-bg-soft/90 backdrop-blur-xl lg:hidden', typing ? 'hidden' : 'grid')} style={{ paddingBottom: 'var(--safe-area-inset-bottom, env(safe-area-inset-bottom))' }} aria-label="Main">
        {TABS.map(({ to, label, icon: IconCmp, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) => cn('flex flex-col items-center gap-1 pt-2.5 pb-2 text-[11px] font-semibold transition-colors', isActive ? 'text-brand-ink' : 'text-faint')}
          >
            {({ isActive }) => (
              <>
                <IconCmp className="h-[22px] w-[22px]" strokeWidth={isActive ? 2.4 : 2} />
                {label}
              </>
            )}
          </NavLink>
        ))}
        <button
          type="button"
          onClick={() => setMoreOpen(true)}
          className={cn('flex flex-col items-center gap-1 pt-2.5 pb-2 text-[11px] font-semibold transition-colors', moreActive || moreOpen ? 'text-brand-ink' : 'text-faint')}
          aria-haspopup="dialog"
          aria-expanded={moreOpen}
        >
          <LayoutGrid className="h-[22px] w-[22px]" strokeWidth={moreActive ? 2.4 : 2} />
          More
        </button>
      </nav>
      {moreOpen && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true" aria-label="More">
          <button type="button" className="animate-fade absolute inset-0 bg-black/50" onClick={() => setMoreOpen(false)} aria-label="Close menu" />
          <div className="animate-rise absolute inset-x-0 bottom-0 flex max-h-[88dvh] flex-col rounded-t-3xl border-t border-line bg-elevated px-4 pt-3" style={{ paddingBottom: 'max(var(--safe-area-inset-bottom, env(safe-area-inset-bottom)), 16px)' }}>
            <div className="mx-auto mb-3 h-1.5 w-10 rounded-full bg-line-strong" />
            <div className="mb-2 flex items-center justify-between px-1">
              <span className="font-display text-lg font-bold text-ink">More</span>
              <button type="button" onClick={() => setMoreOpen(false)} className="grid h-9 w-9 place-items-center rounded-xl text-muted hover:bg-surface" aria-label="Close">
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="grid gap-1.5 overflow-y-auto overscroll-contain sm:grid-cols-2">
              {MORE.map(({ to, label, icon: IconCmp, blurb }) => (
                <Link key={to} to={to} className="flex items-center gap-3 rounded-2xl border border-line bg-surface px-4 py-3 active:bg-surface-2">
                  <span className="grid h-10 w-10 place-items-center rounded-xl bg-brand-gradient text-white">
                    <IconCmp className="h-5 w-5" />
                  </span>
                  <span className="min-w-0">
                    <span className="block font-semibold text-ink">{label}</span>
                    <span className="block text-sm text-muted">{blurb}</span>
                  </span>
                </Link>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
