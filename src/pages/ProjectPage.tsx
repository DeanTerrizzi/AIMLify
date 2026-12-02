import { useState } from 'react';
import { Link, Navigate, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, Circle, Clock, FileCode2, Lock, PencilLine, RotateCcw, Sparkles, Upload } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { Badge, Button, Card, Modal, ProgressBar, SectionTitle } from '@/components/ui';
import { Icon } from '@/content/icons';
import { projectById } from '@/content/projects';
import { editableStarters } from '@/lib/projects';
import { roleById } from '@/lib/roles';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useWorkspace } from '@/store/workspace';
import { projectStatus } from './Projects';

export function ProjectPage() {
  const { projectId = '' } = useParams();
  const project = projectById[projectId];
  const records = useProgress((s) => s.projects);
  const startProject = useProgress((s) => s.startProject);
  const ensure = useWorkspace((s) => s.ensure);
  const resetProject = useWorkspace((s) => s.resetProject);
  const navigate = useNavigate();
  const [confirmReset, setConfirmReset] = useState(false);
  if (!project) return <Navigate to="/projects" replace />;

  const st = projectStatus(project, records);
  const next = project.steps.find((s) => !st.rec?.steps[s.id]);
  const allStepsDone = !next;

  const begin = () => {
    startProject(project.id);
    ensure(project.id, editableStarters(project));
    navigate(allStepsDone ? `/projects/${project.id}/finish` : `/projects/${project.id}/step/${next!.id}`);
  };

  return (
    <div className="mx-auto max-w-4xl">
      <Link to="/projects" className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All projects
      </Link>

      <div className={cn('relative overflow-hidden rounded-3xl bg-gradient-to-br p-6 text-white shadow-xl sm:p-8', project.gradient)}>
        <div className="absolute -top-16 -right-10 h-56 w-56 rounded-full bg-white/10" />
        <div className="relative flex flex-wrap items-start gap-4">
          <div className="grid h-14 w-14 shrink-0 place-items-center rounded-2xl bg-white/20 backdrop-blur">
            <Icon name={project.icon} className="h-7 w-7" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-bold tracking-wide text-white/80 uppercase">Portfolio project {project.order}</div>
            <h1 className="font-display text-3xl leading-tight font-bold sm:text-4xl">{project.title}</h1>
            <p className="mt-2 max-w-2xl text-white/90">{project.tagline}</p>
            <div className="mt-4 flex flex-wrap gap-2 text-sm">
              <span className="inline-flex items-center gap-1 rounded-full bg-white/20 px-3 py-1 backdrop-blur">
                <FileCode2 className="h-4 w-4" /> {project.steps.length} steps
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-white/20 px-3 py-1 backdrop-blur">
                <Clock className="h-4 w-4" /> about {project.hours} hours
              </span>
              {project.roles.map((r) => (
                <span key={r} className="rounded-full bg-white/20 px-3 py-1 backdrop-blur">
                  {roleById[r]?.title ?? r}
                </span>
              ))}
            </div>
          </div>
        </div>
        <div className="relative mt-6 flex flex-wrap items-center gap-3">
          {st.locked && st.requires ? (
            <Link to={`/projects/${st.requires.id}`} className="inline-flex items-center gap-2 rounded-xl bg-white/90 px-4 py-2.5 font-semibold text-slate-900">
              <Lock className="h-4 w-4" /> Finish {st.requires.title} first
            </Link>
          ) : (
            <Button onClick={begin} className="bg-white! text-slate-900! hover:bg-white/90!">
              {st.finished ? 'Review and export' : st.done ? (allStepsDone ? 'Write it up' : `Continue: step ${next!.index + 1}`) : 'Start the project'} <ArrowRight className="h-4 w-4" />
            </Button>
          )}
          <div className="min-w-40 flex-1">
            <ProgressBar value={st.total ? st.done / st.total : 0} className="bg-white/25" barClassName="bg-white" />
            <div className="mt-1 text-xs text-white/80">
              {st.done}/{st.total} steps done{st.finished ? ' · finished' : ''}
              {st.exported ? ' · exported' : ''}
            </div>
          </div>
        </div>
      </div>

      {st.locked && st.requires && (
        <Card className="mt-6 flex items-start gap-3 p-5">
          <Lock className="mt-0.5 h-5 w-5 shrink-0 text-faint" />
          <p className="text-sm text-muted">
            This project runs on the deep-learning library you build in <Link className="font-semibold text-brand-ink" to={`/projects/${st.requires.id}`}>{st.requires.title}</Link>, so it opens once that project is finished.
          </p>
        </Card>
      )}

      <div className="mt-8">
        <Markdown>{project.intro}</Markdown>
      </div>

      <SectionTitle className="mt-10">The steps</SectionTitle>
      <ol className="space-y-2">
        {project.steps.map((s) => {
          const done = Boolean(st.rec?.steps[s.id]);
          const isNext = next?.id === s.id;
          const content = (
            <>
              <span className={cn('grid h-9 w-9 shrink-0 place-items-center rounded-xl text-sm font-bold', done ? 'bg-emerald-500/15 text-good' : isNext ? 'bg-brand/15 text-brand-ink' : 'bg-surface-2 text-faint')}>
                {done ? <CircleCheck className="h-5 w-5" /> : s.index + 1}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block font-semibold text-ink">{s.title}</span>
                <span className="block text-xs text-faint">
                  <code className="font-mono">{s.file}</code> · about {s.minutes} min · {s.xp} XP{s.kind === 'run' ? ' · includes a training run' : ''}
                </span>
              </span>
              {isNext && !st.locked && <Badge tone="brand">Next</Badge>}
              {!st.locked && <ArrowRight className="h-4 w-4 text-faint" />}
            </>
          );
          return (
            <li key={s.id}>
              {st.locked ? (
                <div className="flex items-center gap-3 rounded-2xl border border-line bg-surface px-4 py-3 opacity-70">{content}</div>
              ) : (
                <Link
                  to={`/projects/${project.id}/step/${s.id}`}
                  onClick={() => {
                    startProject(project.id);
                    ensure(project.id, editableStarters(project));
                  }}
                  className="flex items-center gap-3 rounded-2xl border border-line bg-surface px-4 py-3 transition-colors hover:border-line-strong"
                >
                  {content}
                </Link>
              )}
            </li>
          );
        })}
        <li>
          {st.locked ? null : (
            <Link
              to={`/projects/${project.id}/finish`}
              onClick={() => {
                startProject(project.id);
                ensure(project.id, editableStarters(project));
              }}
              className="flex items-center gap-3 rounded-2xl border border-dashed border-line-strong bg-surface px-4 py-3 transition-colors hover:border-brand/50"
            >
              <span className={cn('grid h-9 w-9 shrink-0 place-items-center rounded-xl', st.exported ? 'bg-emerald-500/15 text-good' : 'bg-surface-2 text-faint')}>
                {st.exported ? <CircleCheck className="h-5 w-5" /> : <Upload className="h-4 w-4" />}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block font-semibold text-ink">Write it up and export</span>
                <span className="block text-xs text-faint">Your README, then a ready-to-publish GitHub repository</span>
              </span>
              <PencilLine className="h-4 w-4 text-faint" />
            </Link>
          )}
        </li>
      </ol>

      <Card className="mt-8 flex flex-wrap items-center gap-3 p-5">
        <Sparkles className="h-5 w-5 text-brand-ink" />
        <p className="min-w-0 flex-1 text-sm text-muted">
          Tests check every step, and each step has hints. There are no answers to copy, so the repository you export is your own work.
        </p>
        {st.rec && (
          <Button variant="ghost" size="sm" onClick={() => setConfirmReset(true)}>
            <RotateCcw className="h-4 w-4" /> Start over
          </Button>
        )}
      </Card>

      <Modal open={confirmReset} onClose={() => setConfirmReset(false)} labelledBy="reset-title">
        <h2 id="reset-title" className="font-display text-xl font-bold text-ink">
          Start {project.title} over?
        </h2>
        <p className="mt-2 text-sm text-muted">This puts every file back to its starting code and clears your write-up and results. Steps you’ve passed stay passed. Export first if you want to keep your code.</p>
        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirmReset(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              resetProject(project.id);
              ensure(project.id, editableStarters(project));
              setConfirmReset(false);
            }}
          >
            <RotateCcw className="h-4 w-4" /> Start over
          </Button>
        </div>
      </Modal>
    </div>
  );
}

export function StepStatusIcon({ done }: { done: boolean }) {
  return done ? <CircleCheck className="h-4 w-4 text-good" /> : <Circle className="h-4 w-4 text-faint" />;
}
