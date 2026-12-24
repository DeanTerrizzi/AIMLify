import { NavLink } from 'react-router-dom';
import { BookOpen, Briefcase, Flame, FlaskConical, FolderGit2, GraduationCap, House, Layers, Library, Route, Search, Settings, Target, Trophy, type LucideIcon } from 'lucide-react';
import { Mascot } from '@/components/Mascot';
import { Kbd, ProgressRing } from '@/components/ui';
import { levelProgress, rankFor } from '@/lib/levels';
import { isMac, usesCommandKey } from '@/lib/platform';
import { cn, dayKey } from '@/lib/util';
import { liveStreak, useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';

const NAV: { to: string; label: string; icon: LucideIcon; end?: boolean }[] = [
  { to: '/', label: 'Home', icon: House, end: true },
  { to: '/learn', label: 'Learn', icon: BookOpen },
  { to: '/path', label: 'Your Path', icon: Route },
  { to: '/practice', label: 'Practice Arena', icon: Target },
  { to: '/labs', label: 'Labs', icon: FlaskConical },
  { to: '/projects', label: 'Projects', icon: FolderGit2 },
  { to: '/exams', label: 'Exams', icon: GraduationCap },
  { to: '/interview', label: 'Interview Prep', icon: Briefcase },
  { to: '/flashcards', label: 'Flashcards', icon: Layers },
  { to: '/library', label: 'Library', icon: Library },
  { to: '/profile', label: 'Profile & Badges', icon: Trophy },
];

export function Sidebar() {
  const xp = useProgress((s) => s.xp);
  const streak = useProgress((s) => s.streak);
  const profile = useProgress((s) => s.profile);
  const todayXp = useProgress((s) => s.dailyXp[dayKey()] ?? 0);
  const lp = levelProgress(xp);
  const rank = rankFor(lp.level);
  const days = liveStreak(streak);
  const goal = Math.min(1, todayXp / Math.max(1, profile.dailyGoal));

  return (
    <aside className="relative z-30 hidden w-[252px] shrink-0 flex-col border-r border-line bg-bg-soft/80 backdrop-blur-xl lg:flex">
      <div className={cn('drag flex items-center gap-2.5 px-5 pb-3', isMac ? 'pt-11' : 'pt-5')}>
        <Mascot size={38} float={false} />
        <div className="no-drag">
          <div className="font-display text-lg leading-none font-bold tracking-tight text-ink">AIMLify</div>
          <div className="mt-1 text-[11px] font-medium text-faint">learn AI & ML, for real</div>
        </div>
      </div>

      <button
        type="button"
        onClick={() => useUI.getState().setSearchOpen(true)}
        className="mx-4 mb-3 flex items-center gap-2 rounded-xl border border-line bg-surface px-3 py-2 text-sm text-faint transition-colors hover:border-line-strong hover:text-muted"
      >
        <Search className="h-4 w-4" />
        <span className="flex-1 text-left">Search…</span>
        <Kbd>{usesCommandKey ? '⌘K' : 'Ctrl K'}</Kbd>
      </button>

      <nav className="flex-1 space-y-0.5 overflow-y-auto px-3">
        {NAV.map(({ to, label, icon: IconCmp, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              cn(
                'group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-[0.93rem] font-semibold transition-all',
                isActive ? 'bg-surface text-ink shadow-sm ring-1 ring-line' : 'text-muted hover:bg-surface/60 hover:text-ink',
              )
            }
          >
            {({ isActive }) => (
              <>
                {isActive && <span className="absolute top-2 bottom-2 left-0 w-1 rounded-full bg-brand-gradient" />}
                <IconCmp className={cn('h-[18px] w-[18px] transition-colors', isActive ? 'text-brand-ink' : 'text-faint group-hover:text-muted')} />
                {label}
              </>
            )}
          </NavLink>
        ))}
        <NavLink
          to="/settings"
          className={({ isActive }) => cn('flex items-center gap-3 rounded-xl px-3 py-2.5 text-[0.93rem] font-semibold transition-all', isActive ? 'bg-surface text-ink ring-1 ring-line' : 'text-muted hover:bg-surface/60 hover:text-ink')}
        >
          <Settings className="h-[18px] w-[18px] text-faint" />
          Settings
        </NavLink>
      </nav>

      <div className="m-3 rounded-2xl border border-line bg-surface p-3.5">
        <NavLink to="/profile" className="flex items-center gap-3">
          <ProgressRing value={lp.fraction} size={50} stroke={5}>
            <span className="text-xl">{profile.avatar}</span>
          </ProgressRing>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-bold text-ink">{profile.name || 'Explorer'}</div>
            <div className="truncate text-xs text-muted">
              Lv {lp.level} · {rank.title}
            </div>
            <div className="mt-1 text-[11px] text-faint tabular">
              {lp.into} / {lp.needed} XP
            </div>
          </div>
        </NavLink>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <div className="flex items-center gap-1.5 rounded-xl bg-surface-2 px-2.5 py-1.5" title="Daily streak">
            <Flame className={cn('h-4 w-4', days > 0 ? 'text-orange-500' : 'text-faint')} fill={days > 0 ? 'currentColor' : 'none'} />
            <span className="text-sm font-bold text-ink tabular">{days}</span>
            <span className="text-[11px] text-faint">day{days === 1 ? '' : 's'}</span>
          </div>
          <div className="flex items-center gap-1.5 rounded-xl bg-surface-2 px-2.5 py-1.5" title="Today's goal">
            <ProgressRing value={goal} size={18} stroke={3} colors={['#34d399', '#10b981']} />
            <span className="text-[11px] font-semibold text-muted tabular">
              {todayXp}/{profile.dailyGoal}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}
