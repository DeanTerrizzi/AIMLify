import { useEffect, useRef, useState } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { ArrowLeft, CircleCheck, CircleDashed, Download, FolderOpen, GitBranch, ListChecks, LoaderCircle, PartyPopper, Rocket, Share2, Square } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { Badge, Button, Card, SectionTitle } from '@/components/ui';
import { projectById } from '@/content/projects';
import { countWords, safeFolderName, testFiles, type ProjectMeta } from '@/content/projectFormat';
import { celebrate, playSound } from '@/lib/fx';
import { isElectron, isMobileApp, REPO_URL } from '@/lib/platform';
import { assembleWorkspace, DATA_NOT_LOADED, editableStarters, exportProject, exportReadiness, type ExportOutcome } from '@/lib/projects';
import { python, type RunResult } from '@/lib/python';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';
import { useWorkspace } from '@/store/workspace';
import { TestResults } from './ProjectStep';

export function ProjectFinish() {
  const { projectId = '' } = useParams();
  const project = projectById[projectId];
  const records = useProgress((s) => s.projects);
  const profileName = useProgress((s) => s.profile.name);
  const startProject = useProgress((s) => s.startProject);
  const completeProject = useProgress((s) => s.completeProject);
  const markExported = useProgress((s) => s.markProjectExported);
  const work = useWorkspace((s) => s.work);
  const ensure = useWorkspace((s) => s.ensure);
  const setWriteup = useWorkspace((s) => s.setWriteup);
  const [name, setName] = useState(profileName);
  const [folder, setFolder] = useState(project?.repo ?? '');
  const [exporting, setExporting] = useState(false);
  const [outcome, setOutcome] = useState<ExportOutcome | null>(null);
  const [checking, setChecking] = useState(false);
  const [allTests, setAllTests] = useState<RunResult | null>(null);
  // Live word counts while typing (the store is updated after a short pause).
  const [drafts, setDrafts] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!project) return;
    startProject(project.id);
    ensure(project.id, editableStarters(project));
  }, [project, startProject, ensure]);

  if (!project) return <Navigate to="/projects" replace />;
  const requires = project.requires ? projectById[project.requires] : undefined;
  if (requires && !records[requires.id]?.completedAt) return <Navigate to={`/projects/${project.id}`} replace />;

  const rec = records[project.id];
  const w = work[project.id];
  const readiness = exportReadiness(project, rec?.steps ?? {}, w);
  const images = Object.entries(w?.results ?? {}).filter(([path, v]) => v.startsWith('b64:') && path.endsWith('.png'));

  const runAll = async () => {
    setChecking(true);
    setAllTests(null);
    const files = await assembleWorkspace(project, useWorkspace.getState().work).catch(() => null);
    const timeoutMs = Math.max(...project.steps.map((s) => s.timeout)) * 1000 + 60_000;
    const res = files ? await python.runProject(files, { mode: 'test', target: Object.keys(testFiles(project)), timeoutMs }) : DATA_NOT_LOADED;
    setChecking(false);
    setAllTests(res);
    playSound(res.ok ? 'complete' : 'wrong');
  };

  const doExport = async () => {
    setExporting(true);
    setOutcome(null);
    const result = await exportProject(project, useWorkspace.getState().work, name, folder);
    setExporting(false);
    setOutcome(result);
    if (result.kind === 'folder' || result.kind === 'zip' || result.kind === 'shared') {
      if (!rec?.completedAt) {
        completeProject(project.id, project.title);
        celebrate('big');
      }
      markExported(project.id);
    } else if (result.kind === 'error') {
      useUI.getState().pushToast({ kind: 'error', title: 'Export failed', body: result.message });
    }
  };

  const repoName = safeFolderName(folder || project.repo);

  return (
    <div className="mx-auto max-w-4xl">
      <Link to={`/projects/${project.id}`} className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> {project.title}
      </Link>
      <h1 className="font-display text-3xl font-bold tracking-tight text-ink">Write it up and export</h1>
      <p className="mt-1 max-w-2xl text-muted">
        Reviewers open the README first. Explain what you built and why, in your own words, then export a repository you can put on GitHub.
      </p>

      {/* Checklist */}
      <Card className="mt-6 p-5">
        <div className="mb-3 font-display font-bold text-ink">Before you export</div>
        <ul className="space-y-2 text-sm">
          <li className="flex items-start gap-2">
            {readiness.stepsLeft.length ? <CircleDashed className="mt-0.5 h-4 w-4 shrink-0 text-faint" /> : <CircleCheck className="mt-0.5 h-4 w-4 shrink-0 text-good" />}
            <span>
              Every step’s tests pass ({project.steps.length - readiness.stepsLeft.length}/{project.steps.length})
              {readiness.stepsLeft.length > 0 && (
                <>
                  {' '}
                  · next:{' '}
                  <Link className="font-semibold text-brand-ink" to={`/projects/${project.id}/step/${readiness.stepsLeft[0].id}`}>
                    {readiness.stepsLeft[0].title}
                  </Link>
                </>
              )}
            </span>
          </li>
          <li className="flex items-start gap-2">
            {readiness.writeupLeft.length ? <CircleDashed className="mt-0.5 h-4 w-4 shrink-0 text-faint" /> : <CircleCheck className="mt-0.5 h-4 w-4 shrink-0 text-good" />}
            <span>
              Your write-up is complete ({project.writeup.length - readiness.writeupLeft.length}/{project.writeup.length} sections)
            </span>
          </li>
        </ul>
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <Button size="sm" variant="secondary" onClick={() => void runAll()} disabled={checking}>
            {checking ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <ListChecks className="h-4 w-4" />} Run every test
          </Button>
          {checking && (
            <Button size="sm" variant="ghost" onClick={() => python.stop()}>
              <Square className="h-4 w-4" /> Stop
            </Button>
          )}
          <span className="text-xs text-faint">Optional: a last check that your files still pass together, exactly as GitHub will run them.</span>
        </div>
        {allTests && <TestResults result={allTests} />}
      </Card>

      {/* Write-up */}
      <SectionTitle className="mt-10">Your write-up</SectionTitle>
      <div className="space-y-4">
        {project.writeup.map((section) => {
          const text = w?.writeup[section.id] ?? '';
          const words = countWords(drafts[section.id] ?? text);
          const enough = words >= section.minWords;
          return (
            <Card key={section.id} className="p-5">
              <div className="flex flex-wrap items-center gap-2">
                <div className="font-display font-bold text-ink">{section.title}</div>
                <span className={cn('ml-auto text-xs font-semibold tabular', enough ? 'text-good-ink' : 'text-faint')}>
                  {words}/{section.minWords}+ words
                </span>
              </div>
              <div className="mt-1 text-sm text-muted">
                <Markdown small>{section.prompt}</Markdown>
              </div>
              <WriteupBox value={text} onType={(v) => setDrafts((d) => ({ ...d, [section.id]: v }))} onSave={(v) => setWriteup(project.id, section.id, v)} />
            </Card>
          );
        })}
      </div>

      {images.length > 0 && (
        <>
          <SectionTitle className="mt-10">Your results</SectionTitle>
          <p className="-mt-2 mb-3 text-sm text-muted">These come from your own runs and go into the repository’s results/ folder and README.</p>
          <div className="grid gap-3 sm:grid-cols-2">
            {images.map(([path, v]) => (
              <figure key={path} className="card overflow-hidden p-3">
                <img src={`data:image/png;base64,${v.slice(4)}`} alt={path} className="w-full rounded-lg bg-white" />
                <figcaption className="mt-2 font-mono text-xs text-faint">{path}</figcaption>
              </figure>
            ))}
          </div>
        </>
      )}

      {/* Export */}
      <SectionTitle className="mt-10">Export</SectionTitle>
      <Card className="p-5">
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="block">
            <span className="text-sm font-semibold text-ink">Your name, for the license</span>
            <input value={name} onChange={(e) => setName(e.target.value)} className="mt-1.5 w-full rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 text-ink outline-none focus:border-brand/60" placeholder="Ada Lovelace" />
          </label>
          <label className="block">
            <span className="text-sm font-semibold text-ink">Repository name</span>
            <input value={folder} onChange={(e) => setFolder(e.target.value)} className="mt-1.5 w-full rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 font-mono text-ink outline-none focus:border-brand/60" />
            <span className="mt-1 block text-xs text-faint">Saved as “{repoName}”.</span>
          </label>
        </div>
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <Button variant="primary" size="lg" onClick={() => void doExport()} disabled={!readiness.ready || exporting}>
            {exporting ? <LoaderCircle className="h-5 w-5 animate-spin" /> : isElectron ? <FolderOpen className="h-5 w-5" /> : isMobileApp ? <Share2 className="h-5 w-5" /> : <Download className="h-5 w-5" />}
            {isElectron ? 'Export to a folder' : isMobileApp ? 'Export and share a zip' : 'Download a zip'}
          </Button>
          {!readiness.ready && <span className="text-sm text-faint">Finish the steps and the write-up to export.</span>}
          {rec?.exportedAt && <Badge tone="good">Exported {new Date(rec.exportedAt).toLocaleDateString()}</Badge>}
        </div>
        {outcome?.kind === 'folder' && (
          <div className="animate-rise mt-4 flex items-start gap-3 rounded-xl border border-emerald-400/40 bg-emerald-500/[0.08] p-4 text-sm">
            <PartyPopper className="h-5 w-5 shrink-0 text-good" />
            <div>
              <div className="font-bold text-good-ink">Exported!</div>
              <div className="mt-0.5 break-all text-muted">
                Saved to <code className="font-mono">{outcome.path}</code>
              </div>
            </div>
          </div>
        )}
        {(outcome?.kind === 'zip' || outcome?.kind === 'shared') && (
          <div className="animate-rise mt-4 flex items-start gap-3 rounded-xl border border-emerald-400/40 bg-emerald-500/[0.08] p-4 text-sm">
            <PartyPopper className="h-5 w-5 shrink-0 text-good" />
            <div className="font-bold text-good-ink">{outcome.kind === 'zip' ? `Downloaded ${repoName}.zip.` : 'Shared! Save the zip somewhere you can open on a computer.'}</div>
          </div>
        )}
      </Card>

      <GitHubGuide repo={repoName} />
      <NotebookCard project={project} />
    </div>
  );
}

/** The optional Colab notebook that takes a project further on a free GPU. */
function NotebookCard({ project }: { project: ProjectMeta }) {
  if (!project.notebook) return null;
  const colab = `https://colab.research.google.com/github/${REPO_URL.replace('https://github.com/', '')}/blob/main/notebooks/${project.notebook}.ipynb`;
  return (
    <Card className="mt-6 p-5">
      <div className="mb-2 flex items-center gap-2 font-display font-bold text-ink">
        <Rocket className="h-5 w-5 text-brand-ink" /> Take it further on a GPU
        <Badge>Optional</Badge>
      </div>
      <div className="text-sm text-muted">
        <Markdown small>{`${project.notebookBlurb ?? ''} [**Open the notebook in Colab**](${colab})

Publish your repository on GitHub first, then paste its address into \`MY_REPO\` at the top of the notebook. Colab needs a free Google account, and the code runs on Google’s servers, not on your device.`}</Markdown>
      </div>
    </Card>
  );
}

/** A write-up box that saves after a short pause and when it loses focus, not on every keystroke. */
function WriteupBox({ value, onType, onSave }: { value: string; onType: (v: string) => void; onSave: (v: string) => void }) {
  const [text, setText] = useState(value);
  const latest = useRef({ text, onSave, dirty: false });
  latest.current.onSave = onSave;
  useEffect(() => {
    if (!latest.current.dirty) return;
    const t = setTimeout(() => {
      latest.current.dirty = false;
      onSave(text);
    }, 500);
    return () => clearTimeout(t);
  }, [text, onSave]);
  useEffect(
    () => () => {
      if (latest.current.dirty) latest.current.onSave(latest.current.text);
    },
    [],
  );
  return (
    <textarea
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        latest.current.text = e.target.value;
        latest.current.dirty = true;
        onType(e.target.value);
      }}
      onBlur={() => {
        if (latest.current.dirty) {
          latest.current.dirty = false;
          onSave(text);
        }
      }}
      rows={5}
      className="mt-3 w-full rounded-xl border border-line bg-surface-2 px-3.5 py-3 text-[0.95rem] leading-relaxed text-ink outline-none placeholder:text-faint focus:border-brand/60"
      placeholder="Write in your own words. Markdown works: **bold**, `code`, lists."
    />
  );
}

function GitHubGuide({ repo }: { repo: string }) {
  return (
    <Card className="mt-6 p-5">
      <div className="mb-2 flex items-center gap-2 font-display font-bold text-ink">
        <GitBranch className="h-5 w-5 text-brand-ink" /> Put it on GitHub
      </div>
      <div className="text-sm text-muted">
        <Markdown small>{`1. Sign in at [github.com](https://github.com) (it’s free) and create a **new repository** called \`${repo}\`. Leave “Add a README” unticked: your export already has one.
2. Then either:
   - **GitHub Desktop** (easiest): *File → Add local repository*, choose the \`${repo}\` folder, click **create a repository**, then **Publish repository**.
   - **The command line**, inside the folder:
     \`\`\`bash
     git init
     git add .
     git commit -m "${repo}: first version"
     git branch -M main
     git remote add origin https://github.com/YOUR-USERNAME/${repo}.git
     git push -u origin main
     \`\`\`
3. Open the repository’s **Actions** tab: GitHub runs your tests on every push, and a green tick appears next to your commit when they pass.
4. Pin the repository on your GitHub profile and link it from your CV.

On a phone, unzip the export first (the Files app can do it), or move the zip to a computer: publishing is much easier there.`}</Markdown>
      </div>
    </Card>
  );
}
