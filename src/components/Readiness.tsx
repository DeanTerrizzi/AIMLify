import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, BookOpen, FolderGit2, Gauge, GraduationCap, Mic, Target, type LucideIcon } from 'lucide-react';
import { PARTS, readinessFor, type PartId, type Readiness } from '@/lib/readiness';
import { readinessRoleFor, roleById, ROLES, type ReadinessRoleId } from '@/lib/roles';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { Card, ProgressBar, ProgressRing, SectionTitle, Segmented } from './ui';

const PART_ICON: Record<PartId, LucideIcon> = { knowledge: BookOpen, practice: Target, exams: GraduationCap, projects: FolderGit2, interviews: Mic };

const HONEST = 'Readiness measures what you’ve shown in AIMLify for this role: a guide to what to do next, not a promise of a job. Real interviews test the same areas.';

function useReadiness(role: ReadinessRoleId): Readiness {
  const s = useProgress();
  return useMemo(() => readinessFor(s, role), [s, role]);
}

function ScoreRing({ r, size = 120 }: { r: Readiness; size?: number }) {
  return (
    <ProgressRing value={r.score / 100} size={size} stroke={size > 100 ? 10 : 7}>
      <div className="text-center leading-none">
        <div className={cn('font-display font-bold text-ink tabular', size > 100 ? 'text-4xl' : 'text-xl')}>{r.score}</div>
        {size > 100 && <div className="mt-1 text-[11px] text-faint">of 100</div>}
      </div>
    </ProgressRing>
  );
}

function PartBars({ r }: { r: Readiness }) {
  return (
    <div className="space-y-2.5">
      {PARTS.map((p) => {
        const IconCmp = PART_ICON[p.id];
        const pts = Math.round(p.weight * r.parts[p.id]);
        return (
          <div key={p.id} title={p.blurb}>
            <div className="mb-1 flex items-center gap-2 text-sm">
              <IconCmp className="h-4 w-4 text-faint" />
              <span className="text-ink-soft">{p.label}</span>
              <span className="ml-auto text-xs text-faint tabular">
                {pts}/{p.weight}
              </span>
            </div>
            <ProgressBar value={r.parts[p.id]} className="h-1.5" />
          </div>
        );
      })}
    </div>
  );
}

function NextSteps({ r }: { r: Readiness }) {
  if (!r.next.length) return <p className="text-sm text-muted">You’ve covered everything AIMLify measures for this role. Keep practising, and go and interview!</p>;
  return (
    <div className="space-y-2">
      {r.next.map((step) => {
        const IconCmp = PART_ICON[step.part];
        return (
          <Link key={step.to} to={step.to} className="group flex items-center gap-3 rounded-xl border border-line bg-surface px-3.5 py-2.5 transition-colors hover:border-line-strong">
            <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-brand/15 text-brand-ink">
              <IconCmp className="h-4 w-4" />
            </span>
            <span className="min-w-0 flex-1 text-sm font-semibold text-ink">{step.title}</span>
            <span className="shrink-0 text-xs font-semibold text-good-ink tabular">+{Math.max(1, Math.round(step.gain))}</span>
            <ArrowRight className="h-4 w-4 shrink-0 text-faint transition-transform group-hover:translate-x-0.5" />
          </Link>
        );
      })}
      <div className="text-[11px] text-faint">Numbers show roughly how many readiness points each step could add.</div>
    </div>
  );
}

/** Home: readiness for the learner's target role, with the three most valuable next steps. */
export function ReadinessCard() {
  const profileRole = useProgress((s) => s.profile.role);
  const role = readinessRoleFor(profileRole);
  const r = useReadiness(role);
  return (
    <Card className="p-6" id="readiness-card">
      <SectionTitle
        right={
          <Link to="/profile#readiness" className="text-xs font-semibold text-brand-ink hover:underline">
            All roles
          </Link>
        }
      >
        <span className="inline-flex items-center gap-2">
          <Gauge className="h-5 w-5 text-brand-ink" /> Readiness: {roleById[role].title}
        </span>
      </SectionTitle>
      <div className="grid items-start gap-6 md:grid-cols-[auto_minmax(0,1fr)_minmax(0,1.2fr)]">
        <div className="flex flex-col items-center gap-2">
          <ScoreRing r={r} />
          <div className="text-center text-sm font-semibold text-ink">{r.level}</div>
        </div>
        <PartBars r={r} />
        <div>
          <div className="mb-2 text-xs font-bold tracking-wide text-faint uppercase">Best next steps</div>
          <NextSteps r={r} />
        </div>
      </div>
      <p className="mt-5 text-xs text-faint">
        {HONEST}
        {profileRole === 'curious' && (
          <>
            {' '}
            Showing ML Engineer: choose your target role in <Link to="/settings" className="font-semibold text-brand-ink">Settings</Link>.
          </>
        )}
      </p>
    </Card>
  );
}

/** Profile: every role side by side, and the full breakdown for the one you pick. */
export function ReadinessPanel() {
  const profileRole = useProgress((s) => s.profile.role);
  const s = useProgress();
  const [role, setRole] = useState<ReadinessRoleId>(() => readinessRoleFor(profileRole));
  const all = useMemo(() => ROLES.map((x) => readinessFor(s, x.id)), [s]);
  const r = all.find((x) => x.role === role) ?? all[0];
  return (
    <Card className="p-6" id="readiness">
      <SectionTitle>
        <span className="inline-flex items-center gap-2">
          <Gauge className="h-5 w-5 text-brand-ink" /> Readiness by role
        </span>
      </SectionTitle>
      <div className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-5">
        {all.map((x) => (
          <button
            key={x.role}
            type="button"
            onClick={() => setRole(x.role)}
            className={cn('flex flex-col items-center gap-1.5 rounded-2xl border p-3 transition-colors', x.role === role ? 'border-brand/60 bg-brand/10' : 'border-line hover:border-line-strong')}
          >
            <ScoreRing r={x} size={56} />
            <span className="text-xs font-semibold text-ink">{roleById[x.role].title}</span>
          </button>
        ))}
      </div>
      <div className="mb-4 sm:hidden">
        <Segmented size="sm" value={role} onChange={setRole} options={ROLES.map((x) => ({ value: x.id, label: x.short }))} />
      </div>
      <div className="mb-3">
        <div className="font-display text-lg font-bold text-ink">
          {roleById[role].title}: {r.score}/100 · {r.level}
        </div>
        <div className="text-sm text-muted">{roleById[role].blurb}</div>
      </div>
      <div className="grid gap-6 md:grid-cols-2">
        <PartBars r={r} />
        <div>
          <div className="mb-2 text-xs font-bold tracking-wide text-faint uppercase">Best next steps</div>
          <NextSteps r={r} />
        </div>
      </div>
      <p className="mt-5 text-xs text-faint">{HONEST}</p>
    </Card>
  );
}
