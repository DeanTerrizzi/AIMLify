import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, CircleX, FileCode2, FlaskConical, Lightbulb, ListChecks, Lock, Play, RotateCcw, Square } from 'lucide-react';
import { CodeEditor } from '@/components/CodeEditor';
import { OutputConsole, PythonStatusPill } from '@/components/CodeExercise';
import { Markdown } from '@/components/Markdown';
import { ReportMistake } from '@/components/ReportMistake';
import { Badge, Button, Card, Modal } from '@/components/ui';
import { projectById } from '@/content/projects';
import type { Project } from '@/content/projectFormat';
import { celebrate, playSound } from '@/lib/fx';
import { assembleWorkspace, DATA_NOT_LOADED, editableFiles, editableStarters } from '@/lib/projects';
import { python, type RunResult, type TestOutcome } from '@/lib/python';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useWorkspace } from '@/store/workspace';

interface FileEntry {
  path: string;
  editable: boolean;
  group: string;
}

/** "test_backward_through_broadcast" → "backward through broadcast" */
export function testLabel(name: string): string {
  const base = name.replace(/\[.*\]$/, '').replace(/^test_?/, '');
  const params = name.match(/\[(.*)\]$/)?.[1];
  return `${base.replace(/_/g, ' ')}${params ? ` (${params})` : ''}`;
}

export function TestResults({ result }: { result: RunResult }) {
  const tests = result.tests ?? [];
  const passed = tests.filter((t) => t.outcome === 'passed').length;
  if (!tests.length) {
    return (
      <div className="animate-rise mt-3 rounded-xl border border-rose-400/40 bg-rose-500/[0.07] px-4 py-3">
        <div className="flex items-center gap-2 font-bold text-bad-ink">
          <CircleX className="h-5 w-5" /> {result.phase === 'timeout' ? 'Out of time' : result.phase === 'stopped' ? 'Stopped' : 'The tests didn’t run'}
        </div>
        {result.error && <pre className="mt-2 max-h-72 overflow-auto font-mono text-xs whitespace-pre-wrap text-ink-soft">{result.error}</pre>}
      </div>
    );
  }
  return (
    <div className={cn('animate-rise mt-3 overflow-hidden rounded-xl border', result.ok ? 'border-emerald-400/40 bg-emerald-500/[0.06]' : 'border-rose-400/40 bg-rose-500/[0.05]')}>
      <div className={cn('flex items-center gap-2 border-b px-4 py-2.5 font-bold', result.ok ? 'border-emerald-400/25 text-good-ink' : 'border-rose-400/25 text-bad-ink')}>
        {result.ok ? <CircleCheck className="h-5 w-5" /> : <CircleX className="h-5 w-5" />}
        {result.ok ? `All ${tests.length} tests passed` : `${passed} of ${tests.length} tests passed`}
        {result.ms !== undefined && <span className="ml-auto text-xs font-normal text-faint">{(result.ms / 1000).toFixed(1)} s</span>}
      </div>
      <ul className="divide-y divide-line/60">
        {tests.map((t: TestOutcome, i) => {
          const failIndex = tests.slice(0, i).filter((x) => x.outcome !== 'passed').length;
          return (
            <li key={`${t.name}-${i}`} className="px-4 py-2 text-sm">
              {t.message ? (
                // The first two failures open by default; the rest stay one tap away.
                <details open={failIndex < 2} className="group">
                  <summary className="flex cursor-pointer list-none items-center gap-2">
                    <CircleX className="h-4 w-4 shrink-0 text-bad" />
                    <span className="min-w-0 flex-1 font-semibold text-ink">{testLabel(t.name)}</span>
                    <span className="text-xs text-faint group-open:hidden">details</span>
                  </summary>
                  <pre className="mt-1.5 ml-6 max-h-60 overflow-auto rounded-lg bg-[var(--am-code-bg)] p-2.5 font-mono text-[0.75rem] leading-relaxed whitespace-pre-wrap text-ink-soft">{t.message}</pre>
                </details>
              ) : (
                <div className="flex items-center gap-2">
                  {t.outcome === 'passed' ? <CircleCheck className="h-4 w-4 shrink-0 text-good" /> : <CircleX className="h-4 w-4 shrink-0 text-bad" />}
                  <span className={cn('min-w-0 flex-1', t.outcome === 'passed' ? 'text-ink-soft' : 'font-semibold text-ink')}>{testLabel(t.name)}</span>
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function fileEntries(project: Project): FileEntry[] {
  const dep = project.requires ? projectById[project.requires] : undefined;
  const isCode = (p: string) => /\.(py|txt|md|json|toml|cfg)$/.test(p) && !p.startsWith('data/');
  const entries: FileEntry[] = editableFiles(project).map((path) => ({ path, editable: true, group: 'Your files' }));
  for (const path of Object.keys(project.given).filter(isCode)) entries.push({ path, editable: false, group: 'Provided' });
  if (dep) {
    for (const path of [...editableFiles(dep), ...Object.keys(dep.given).filter(isCode)]) {
      if (!entries.some((e) => e.path === path)) entries.push({ path, editable: false, group: `From ${dep.title}` });
    }
  }
  return entries;
}

export function ProjectStep() {
  const { projectId = '', stepId = '' } = useParams();
  const project = projectById[projectId];
  const step = project?.steps.find((s) => s.id === stepId);
  const records = useProgress((s) => s.projects);
  const rec = records[projectId];
  const startProject = useProgress((s) => s.startProject);
  const passStep = useProgress((s) => s.passProjectStep);
  const takeHint = useProgress((s) => s.takeProjectHint);
  const work = useWorkspace((s) => s.work);
  const ensure = useWorkspace((s) => s.ensure);
  const setFile = useWorkspace((s) => s.setFile);
  const addResults = useWorkspace((s) => s.addResults);

  const [activePath, setActivePath] = useState(step?.file ?? '');
  // Unsaved typing, tagged with its file so it can never be saved into a different one.
  const [draft, setDraft] = useState<{ path: string; text: string } | null>(null);
  const [running, setRunning] = useState<null | 'test' | 'run'>(null);
  const [output, setOutput] = useState('');
  const [result, setResult] = useState<RunResult | null>(null);
  const [testResult, setTestResult] = useState<RunResult | null>(null);
  const [justPassed, setJustPassed] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const commitTimer = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => {
    if (!project) return;
    startProject(project.id);
    ensure(project.id, editableStarters(project));
    python.warmUp();
  }, [project, startProject, ensure]);

  const commit = useCallback(() => {
    clearTimeout(commitTimer.current);
    if (project && draft) setFile(project.id, draft.path, draft.text);
  }, [project, draft, setFile]);
  const commitRef = useRef(commit);
  commitRef.current = commit;

  // A new step starts on its own file with a clean console (saving any typing first).
  useEffect(() => {
    commitRef.current();
    setActivePath(step?.file ?? '');
    setOutput('');
    setResult(null);
    setTestResult(null);
    setJustPassed(false);
    setDraft(null);
  }, [step?.id, step?.file]);

  const entries = useMemo(() => (project ? fileEntries(project) : []), [project]);
  const dep = project?.requires ? projectById[project.requires] : undefined;
  const active = entries.find((e) => e.path === activePath) ?? entries[0];

  const stored = useCallback(
    (path: string): string => {
      if (!project) return '';
      if (path in project.given) return project.given[path];
      if (editableFiles(project).includes(path)) return work[project.id]?.files[path] ?? editableStarters(project)[path] ?? '';
      if (dep) return work[dep.id]?.files[path] ?? dep.given[path] ?? editableStarters(dep)[path] ?? '';
      return '';
    },
    [project, dep, work],
  );

  // Typing updates a local draft; it is saved after a short pause, before every run and on leaving.
  useEffect(() => {
    if (!draft) return;
    commitTimer.current = setTimeout(() => commitRef.current(), 600);
    return () => clearTimeout(commitTimer.current);
  }, [draft]);
  useEffect(() => () => commitRef.current(), []);

  if (!project || !step) return <Navigate to={project ? `/projects/${project.id}` : '/projects'} replace />;
  const requires = project.requires ? projectById[project.requires] : undefined;
  if (requires && !records[requires.id]?.completedAt) return <Navigate to={`/projects/${project.id}`} replace />;

  const passed = Boolean(rec?.steps[step.id]);
  const hintsShown = Math.min(rec?.hints[step.id] ?? 0, step.hints.length);
  const prev = project.steps[step.index - 1];
  const next = project.steps[step.index + 1];
  const value = draft && draft.path === active?.path ? draft.text : stored(active?.path ?? '');

  const execute = async (mode: 'test' | 'run') => {
    if (running) return;
    commit();
    setDraft(null);
    setRunning(mode);
    setOutput('');
    setResult(null);
    if (mode === 'test') setTestResult(null);
    // The store now holds the freshest files (the draft was just saved).
    const files = await assembleWorkspace(project, useWorkspace.getState().work).catch(() => null);
    const res = files
      ? await python.runProject(files, {
          mode,
          target: mode === 'test' ? step.testFile : (step.run ?? step.file),
          onOutput: (t) => setOutput((o) => o + t),
          timeoutMs: step.timeout * 1000,
        })
      : DATA_NOT_LOADED;
    setRunning(null);
    setResult(res);
    if (res.files) addResults(project.id, res.files);
    if (mode === 'test') {
      setTestResult(res);
      if (res.ok) {
        playSound('complete');
        if (!passed) {
          celebrate('small');
          passStep(project.id, step.id, step.xp, step.title);
          setJustPassed(true);
        }
      } else playSound('wrong');
    }
  };

  const groups = [...new Set(entries.map((e) => e.group))];

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <Link to={`/projects/${project.id}`} className="inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
          <ArrowLeft className="h-4 w-4" /> {project.title}
        </Link>
        <span className="text-sm text-faint">
          · Step {step.index + 1} of {project.steps.length}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <PythonStatusPill />
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
        {/* Instructions */}
        <div className="min-w-0 space-y-4">
          <Card className="p-5 sm:p-6">
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <Badge tone="brand">Step {step.index + 1}</Badge>
              {step.kind === 'run' && (
                <Badge tone="info">
                  <FlaskConical className="h-3 w-3" /> training run
                </Badge>
              )}
              {passed && (
                <Badge tone="good">
                  <CircleCheck className="h-3.5 w-3.5" /> Passed
                </Badge>
              )}
              <span className="ml-auto text-xs text-faint">
                about {step.minutes} min · {step.xp} XP
              </span>
            </div>
            <h1 className="font-display text-2xl leading-tight font-bold text-ink">{step.title}</h1>
            <div className="mt-1 text-sm text-muted">
              You’ll write <code className="font-mono text-ink-soft">{step.file}</code>
              {step.run && step.run !== step.file ? (
                <>
                  {' '}
                  and run <code className="font-mono text-ink-soft">{step.run}</code>
                </>
              ) : null}
              .
            </div>
            <div className="mt-4">
              <Markdown small>{step.prompt}</Markdown>
            </div>
          </Card>

          <Card className="p-5">
            <div className="mb-2 flex items-center gap-2 font-display font-bold text-ink">
              <Lightbulb className="h-5 w-5 text-amber-500" /> Hints
              <span className="ml-auto text-xs font-normal text-faint">
                {hintsShown}/{step.hints.length} shown
              </span>
            </div>
            {hintsShown === 0 && <p className="text-sm text-muted">Stuck? Hints nudge you in the right direction without giving the code away. Each one trims a little XP from this step.</p>}
            <ol className="space-y-2">
              {step.hints.slice(0, hintsShown).map((h, i) => (
                <li key={i} className="animate-rise rounded-xl border border-amber-400/30 bg-amber-500/[0.07] px-4 py-3">
                  <div className="mb-1 text-xs font-bold text-amber-600 dark:text-amber-300">Hint {i + 1}</div>
                  <Markdown small>{h}</Markdown>
                </li>
              ))}
            </ol>
            {hintsShown < step.hints.length && (
              <Button size="sm" variant="ghost" className="mt-2" onClick={() => takeHint(project.id, step.id)}>
                <Lightbulb className="h-4 w-4" /> Show hint {hintsShown + 1}
              </Button>
            )}
          </Card>
        </div>

        {/* Workspace */}
        <div className="min-w-0">
          <Card className="overflow-hidden p-0">
            <div className="flex gap-1 overflow-x-auto border-b border-line px-2 pt-2">
              {groups.map((g) => (
                <div key={g} className="flex shrink-0 items-end gap-1">
                  {entries
                    .filter((e) => e.group === g)
                    .map((e) => (
                      <button
                        key={e.path}
                        type="button"
                        onClick={() => {
                          commit();
                          setDraft(null);
                          setActivePath(e.path);
                        }}
                        title={`${e.path}${e.editable ? '' : ` (${g.toLowerCase()}, read-only)`}`}
                        className={cn(
                          'inline-flex shrink-0 items-center gap-1.5 rounded-t-lg border border-b-0 px-3 py-1.5 font-mono text-xs transition-colors',
                          e.path === active?.path ? 'border-line bg-[var(--am-code-bg)] text-ink' : 'border-transparent text-muted hover:text-ink',
                          e.path === step.file && 'font-bold',
                        )}
                      >
                        {e.editable ? <FileCode2 className="h-3.5 w-3.5" /> : <Lock className="h-3 w-3" />}
                        {e.path.split('/').pop()}
                      </button>
                    ))}
                  {g !== groups[groups.length - 1] && <span className="mx-1 mb-2 h-4 w-px self-end bg-line" />}
                </div>
              ))}
            </div>
            <div className="flex items-center gap-2 bg-[var(--am-code-bg)] px-3 py-1.5 text-xs text-faint">
              <span className="truncate font-mono">{active?.path}</span>
              {!active?.editable && <span className="ml-auto shrink-0">{active?.group === 'Provided' ? 'Provided for you' : active?.group}: read-only</span>}
            </div>
            <CodeEditor key={active?.path} value={value} onChange={active?.editable ? (text) => setDraft({ path: active.path, text }) : undefined} readOnly={!active?.editable} onRun={() => void execute('test')} minHeight="340px" maxHeight="68vh" />
          </Card>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Button variant="primary" onClick={() => void execute('test')} disabled={Boolean(running)}>
              <ListChecks className="h-4 w-4" /> {running === 'test' ? 'Testing…' : 'Run the tests'}
            </Button>
            {step.run && (
              <Button variant="secondary" onClick={() => void execute('run')} disabled={Boolean(running)}>
                <Play className="h-4 w-4" /> {running === 'run' ? 'Running…' : `Run ${step.run.split('/').pop()}`}
              </Button>
            )}
            {running && (
              <Button variant="ghost" onClick={() => python.stop()}>
                <Square className="h-4 w-4" /> Stop
              </Button>
            )}
            {active?.editable && (
              <Button variant="ghost" size="sm" className="ml-auto" onClick={() => setConfirmReset(true)}>
                <RotateCcw className="h-4 w-4" /> Reset file
              </Button>
            )}
          </div>
          <div className="keyboard-hint mt-1 text-xs text-faint">Tip: ⌘/Ctrl + Enter runs the tests.{step.kind === 'run' ? ' Training runs can take a few minutes.' : ''}</div>

          {justPassed && (
            <div className="animate-rise mt-4 flex flex-wrap items-center gap-3 rounded-2xl border border-emerald-400/40 bg-emerald-500/[0.08] p-4">
              <CircleCheck className="h-6 w-6 text-good" />
              <div className="min-w-0 flex-1">
                <div className="font-bold text-good-ink">Step {step.index + 1} done!</div>
                <div className="text-sm text-muted">{next ? `Next: ${next.title}` : 'Every step is done. Time to write it up and export.'}</div>
              </div>
              <Link to={next ? `/projects/${project.id}/step/${next.id}` : `/projects/${project.id}/finish`}>
                <Button variant="primary">
                  {next ? 'Next step' : 'Write it up'} <ArrowRight className="h-4 w-4" />
                </Button>
              </Link>
            </div>
          )}

          {(running || result) && (running === 'run' || result?.phase !== 'tests') && <OutputConsole output={output} result={result} running={Boolean(running)} />}
          {running === 'test' && <div className="mt-3 text-sm text-muted">Running the tests…</div>}
          {testResult && <TestResults result={testResult} />}
        </div>
      </div>

      <div className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-5">
        {prev ? (
          <Link to={`/projects/${project.id}/step/${prev.id}`} className="inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
            <ArrowLeft className="h-4 w-4" /> {prev.title}
          </Link>
        ) : (
          <span />
        )}
        <Link to={next ? `/projects/${project.id}/step/${next.id}` : `/projects/${project.id}/finish`} className="inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
          {next ? next.title : 'Write-up and export'} <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
      <ReportMistake kind="Project step" title={`${project.title}, ${step.title}`} id={`${project.id}/${step.id}`} className="mt-8" />

      <Modal open={confirmReset} onClose={() => setConfirmReset(false)} labelledBy="reset-file">
        <h2 id="reset-file" className="font-display text-xl font-bold text-ink">
          Reset {active?.path.split('/').pop()}?
        </h2>
        <p className="mt-2 text-sm text-muted">This replaces your code in this file with the starting code. It can’t be undone.</p>
        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirmReset(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              if (active) setFile(project.id, active.path, editableStarters(project)[active.path] ?? '');
              setDraft(null);
              setConfirmReset(false);
            }}
          >
            <RotateCcw className="h-4 w-4" /> Reset
          </Button>
        </div>
      </Modal>
    </div>
  );
}
