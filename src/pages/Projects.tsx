import { Link } from 'react-router-dom';
import { ArrowRight, CircleCheck, Clock, FileSearch, FlaskConical, FolderGit2, GitBranch, Lightbulb, Lock, PencilLine, Upload } from 'lucide-react';
import { Badge, Card, PageHeader, ProgressBar, SectionTitle } from '@/components/ui';
import { Icon } from '@/content/icons';
import { projectById, projects } from '@/content/projects';
import type { Project, ProjectKind } from '@/content/projectFormat';
import { roleById } from '@/lib/roles';
import { cn } from '@/lib/util';
import { useProgress, type ProjectRecord } from '@/store/progress';

export function projectStatus(project: Project, records: Record<string, ProjectRecord>) {
  const rec = records[project.id];
  const done = project.steps.filter((s) => rec?.steps[s.id]).length;
  const requires = project.requires ? projectById[project.requires] : undefined;
  const locked = Boolean(requires && !records[requires.id]?.completedAt);
  return { rec, done, total: project.steps.length, locked, requires, finished: Boolean(rec?.completedAt), exported: Boolean(rec?.exportedAt) };
}

const GROUPS: Record<ProjectKind, { title: string; blurb: string; icon: typeof FolderGit2 }> = {
  portfolio: { title: 'Portfolio projects', blurb: 'Build something real, export it as a GitHub repository, and talk about it in interviews.', icon: FolderGit2 },
  replication: { title: 'Paper replications', blurb: 'Re-run a famous result at small scale: read the claim, predict, implement, test it, and report honestly whether it held up.', icon: FlaskConical },
  research: { title: 'Research project', blurb: 'An open question of your choosing, answered with proper experiments and written up as a short paper.', icon: FileSearch },
};

export function Projects() {
  const records = useProgress((s) => s.projects);
  const finished = projects.filter((p) => records[p.id]?.completedAt).length;
  const kinds = (Object.keys(GROUPS) as ProjectKind[]).filter((k) => projects.some((p) => p.kind === k));
  return (
    <div>
      <PageHeader
        eyebrow="Portfolio"
        title="Projects that prove it"
        subtitle={`${projects.length} projects, built step by step and checked by tests: portfolio pieces, paper replications and a research project. Each one exports as a GitHub repository with your code, its tests, your results and your write-up: proof a hiring manager or an admissions committee can open and run.`}
        icon={<FolderGit2 className="h-7 w-7" />}
        right={
          <Badge tone="brand">
            {finished}/{projects.length} finished
          </Badge>
        }
      />

      {kinds.map((k) => {
        const g = GROUPS[k];
        return (
          <section key={k} className="mb-10">
            {kinds.length > 1 && (
              <div className="mb-4">
                <SectionTitle className="mb-1">
                  <span className="inline-flex items-center gap-2">
                    <g.icon className="h-5 w-5 text-brand-ink" /> {g.title}
                  </span>
                </SectionTitle>
                <p className="text-sm text-muted">{g.blurb}</p>
              </div>
            )}
            <div className="grid gap-5 md:grid-cols-2">
              {projects
                .filter((p) => p.kind === k)
                .map((p) => (
                  <ProjectCard key={p.id} project={p} records={records} />
                ))}
            </div>
          </section>
        );
      })}

      <SectionTitle className="mt-10">How projects work</SectionTitle>
      <div className="grid gap-4 md:grid-cols-3">
        {[
          { icon: <Lightbulb className="h-5 w-5" />, title: 'Build it, step by step', body: 'Each step explains one piece and gives you a file to write. Tests check your work, and hints help when you’re stuck. There are no answers to copy: the code you export is yours.' },
          { icon: <PencilLine className="h-5 w-5" />, title: 'Write it up', body: 'Explain what you built, the decisions you made and what you’d do next. That write-up becomes your README, the first thing a reviewer reads.' },
          { icon: <Upload className="h-5 w-5" />, title: 'Export and publish', body: 'Export a ready-made repository: code, tests, results, license and a GitHub Actions workflow that runs your tests. A short guide walks you through putting it on GitHub.' },
        ].map((x) => (
          <Card key={x.title} className="p-5">
            <div className="mb-3 grid h-10 w-10 place-items-center rounded-xl bg-brand/15 text-brand-ink">{x.icon}</div>
            <div className="font-display font-bold text-ink">{x.title}</div>
            <p className="mt-1 text-sm text-muted">{x.body}</p>
          </Card>
        ))}
      </div>
      <p className="mt-6 text-sm text-faint">
        Projects run Python inside the app. The first run downloads a few test packages, and after that they work without a connection. They’re easiest on a computer or tablet: there’s a fair amount of code.
      </p>
    </div>
  );
}

function ProjectCard({ project, records }: { project: Project; records: Record<string, ProjectRecord> }) {
  const st = projectStatus(project, records);
  const hours = project.hours;
  return (
    <Link to={`/projects/${project.id}`} className="card group flex flex-col overflow-hidden transition-all hover:-translate-y-1 hover:border-line-strong">
      <div className={cn('relative flex min-h-36 flex-col justify-end bg-gradient-to-br p-5 text-white', project.gradient)}>
        <div className="absolute -top-8 -right-8 h-36 w-36 rounded-full bg-white/15 transition-transform duration-500 group-hover:scale-125" />
        <div className="relative flex items-center gap-3">
          <div className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-white/20 backdrop-blur">
            <Icon name={project.icon} className="h-6 w-6" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-bold tracking-wide text-white/80 uppercase">{project.kind === 'replication' ? `Replication · ${project.paper}` : project.kind === 'research' ? 'Research project' : `Project ${project.order}`}</div>
            <div className="font-display text-xl leading-tight font-bold">{project.title}</div>
          </div>
        </div>
        <span className="absolute top-3 right-3 inline-flex items-center gap-1 rounded-full bg-white/25 px-2 py-0.5 text-xs font-semibold backdrop-blur">
          {st.locked ? (
            <>
              <Lock className="h-3.5 w-3.5" /> locked
            </>
          ) : st.exported ? (
            <>
              <GitBranch className="h-3.5 w-3.5" /> exported
            </>
          ) : st.finished ? (
            <>
              <CircleCheck className="h-3.5 w-3.5" /> finished
            </>
          ) : st.done ? (
            `${st.done}/${st.total} steps`
          ) : (
            'not started'
          )}
        </span>
      </div>
      <div className="flex flex-1 flex-col p-5">
        <p className="text-sm text-muted">{project.tagline}</p>
        <div className="mt-3 flex flex-wrap gap-1.5">
          {project.roles.map((r) => (
            <Badge key={r}>{roleById[r]?.title ?? r}</Badge>
          ))}
        </div>
        <div className="mt-auto pt-4">
          <ProgressBar value={st.total ? st.done / st.total : 0} />
          <div className="mt-2 flex items-center justify-between text-xs text-faint">
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3.5 w-3.5" /> {project.steps.length} steps · about {hours} hours
            </span>
            {st.locked && st.requires ? (
              <span>Unlocks after {st.requires.title}</span>
            ) : (
              <span className="inline-flex items-center gap-1 font-semibold text-brand-ink">
                {st.done ? 'Continue' : 'Start'} <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
              </span>
            )}
          </div>
        </div>
      </div>
    </Link>
  );
}
