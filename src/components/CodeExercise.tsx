import { useCallback, useEffect, useState } from 'react';
import { CircleCheck, CircleX, Code2, Eye, Lightbulb, LoaderCircle, Play, RotateCcw, Square, Terminal } from 'lucide-react';
import type { CodeExercise as Exercise } from '@/content/types';
import { playSound, celebrate } from '@/lib/fx';
import { python, usePythonStatus, type RunResult } from '@/lib/python';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { CodeEditor } from './CodeEditor';
import { Markdown } from './Markdown';
import { Badge, Button } from './ui';

const draftKey = (id: string) => `am-code:${id}`;

function loadDraft(id: string, fallback: string) {
  try {
    return localStorage.getItem(draftKey(id)) ?? fallback;
  } catch {
    return fallback;
  }
}

export function PythonStatusPill() {
  const { status, detail } = usePythonStatus();
  if (status === 'ready') return <Badge tone="good">🐍 Python ready</Badge>;
  if (status === 'loading')
    return (
      <Badge tone="info">
        <LoaderCircle className="h-3 w-3 animate-spin" /> {detail || 'Loading Python…'}
      </Badge>
    );
  if (status === 'error') return <Badge tone="bad">{detail || 'Python unavailable'}</Badge>;
  return <Badge>Python sleeps until you run code</Badge>;
}

export function OutputConsole({ output, result, running }: { output: string; result: RunResult | null; running: boolean }) {
  if (!output && !result && !running) return null;
  return (
    <div className="mt-3 overflow-hidden rounded-2xl border border-line bg-[var(--am-code-bg)]">
      <div className="flex items-center gap-2 border-b border-line px-3.5 py-2 text-xs font-semibold text-muted">
        <Terminal className="h-3.5 w-3.5" /> Output
        {result?.ms !== undefined && <span className="ml-auto font-normal text-faint">{result.ms.toFixed(0)} ms</span>}
      </div>
      <pre className="max-h-72 overflow-auto px-4 py-3 font-mono text-[0.82rem] leading-relaxed whitespace-pre-wrap text-ink-soft">
        {output}
        {running && <span className="text-faint">Running…</span>}
        {result && !result.ok && result.phase !== 'tests' && result.error && <span className="text-bad-ink">{`${output ? '\n' : ''}${result.error}`}</span>}
        {!output && result?.ok && !result.figures?.length && <span className="text-faint">(no output)</span>}
      </pre>
      {result?.figures && result.figures.length > 0 && (
        <div className="grid gap-3 border-t border-line p-3 sm:grid-cols-2">
          {result.figures.map((b64, i) => (
            <img key={i} src={`data:image/png;base64,${b64}`} alt={`Figure ${i + 1}`} className="w-full rounded-xl bg-white" />
          ))}
        </div>
      )}
    </div>
  );
}

export function CodeExercise({ exercise, onPass, compactHeader }: { exercise: Exercise; onPass?: () => void; compactHeader?: boolean }) {
  const passed = useProgress((s) => Boolean(s.exercises[exercise.id]));
  const passExercise = useProgress((s) => s.passExercise);
  const [code, setCode] = useState(() => loadDraft(exercise.id, exercise.starter));
  const [output, setOutput] = useState('');
  const [result, setResult] = useState<RunResult | null>(null);
  const [testResult, setTestResult] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(false);
  const [showHint, setShowHint] = useState(false);
  const [showSolution, setShowSolution] = useState(false);

  useEffect(() => {
    void python.prepare();
  }, []);

  useEffect(() => {
    const t = setTimeout(() => {
      try {
        localStorage.setItem(draftKey(exercise.id), code);
      } catch {
        /* ignore */
      }
    }, 400);
    return () => clearTimeout(t);
  }, [code, exercise.id]);

  const execute = useCallback(
    async (withTests: boolean) => {
      if (running) return;
      setRunning(true);
      setOutput('');
      setResult(null);
      if (withTests) setTestResult(null);
      const res = await python.run(code, {
        tests: withTests ? exercise.tests : undefined,
        onOutput: (t) => setOutput((o) => o + t),
        // ML code (scikit-learn fits, NumPy training loops) can be slow in WebAssembly on phones.
        timeoutMs: 60_000,
      });
      setRunning(false);
      setResult(res);
      if (withTests) {
        setTestResult(res);
        if (res.ok) {
          playSound('complete');
          if (!passed) celebrate('small');
          passExercise(exercise.id);
          onPass?.();
        } else {
          playSound('wrong');
        }
      }
    },
    [code, exercise, passExercise, onPass, passed, running],
  );

  const run = useCallback(() => void execute(false), [execute]);

  return (
    <div data-am="exercise" className="my-8 rounded-3xl border border-line bg-surface p-5" onFocusCapture={() => python.warmUp()}>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <div className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-cyan-400 to-indigo-500 text-white">
          <Code2 className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1 basis-[calc(100%-3rem)] sm:basis-auto">
          {!compactHeader && <div className="text-xs font-bold tracking-wide text-brand-ink uppercase">Coding exercise</div>}
          <div className="font-display text-lg font-bold text-ink">{exercise.title}</div>
        </div>
        {passed && (
          <Badge tone="good">
            <CircleCheck className="h-3.5 w-3.5" /> Passed
          </Badge>
        )}
        <PythonStatusPill />
      </div>
      {exercise.prompt && (
        <div className="mb-4">
          <Markdown small>{exercise.prompt}</Markdown>
        </div>
      )}
      <CodeEditor value={code} onChange={setCode} onRun={run} />
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="secondary" onClick={run} disabled={running}>
          <Play className="h-4 w-4" /> Run
        </Button>
        <Button variant="primary" onClick={() => void execute(true)} disabled={running}>
          <CircleCheck className="h-4 w-4" /> Check solution
        </Button>
        {running && (
          <Button variant="ghost" onClick={() => python.stop()}>
            <Square className="h-4 w-4" /> Stop
          </Button>
        )}
        <div className="ml-auto flex flex-wrap gap-1">
          {exercise.hint && (
            <Button size="sm" variant="ghost" onClick={() => setShowHint((v) => !v)}>
              <Lightbulb className="h-4 w-4" /> Hint
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => setCode(exercise.starter)} title="Reset to starter code">
            <RotateCcw className="h-4 w-4" /> Reset
          </Button>
          {exercise.solution && (
            <Button size="sm" variant="ghost" onClick={() => setShowSolution((v) => !v)}>
              <Eye className="h-4 w-4" /> {showSolution ? 'Hide' : 'Solution'}
            </Button>
          )}
        </div>
      </div>
      <div className="keyboard-hint mt-1 text-xs text-faint">Tip: press ⌘/Ctrl + Enter to run.</div>

      {showHint && exercise.hint && (
        <div className="animate-rise mt-3 rounded-xl border border-amber-400/30 bg-amber-500/[0.07] px-4 py-3">
          <Markdown small>{exercise.hint}</Markdown>
        </div>
      )}

      <OutputConsole output={output} result={result} running={running} />

      {testResult && testResult.phase !== 'load' && (
        <div
          className={cn(
            'animate-rise mt-3 flex items-start gap-3 rounded-xl border px-4 py-3',
            testResult.ok ? 'border-emerald-400/40 bg-emerald-500/[0.08]' : 'border-rose-400/40 bg-rose-500/[0.07]',
          )}
        >
          {testResult.ok ? <CircleCheck className="mt-0.5 h-5 w-5 shrink-0 text-good" /> : <CircleX className="mt-0.5 h-5 w-5 shrink-0 text-bad" />}
          <div className="min-w-0 text-sm">
            <div className={cn('font-bold', testResult.ok ? 'text-good-ink' : 'text-bad-ink')}>
              {testResult.ok ? 'All tests passed! 🎉' : testResult.phase === 'tests' ? 'A test failed' : 'Your code raised an error'}
            </div>
            {!testResult.ok && testResult.error && <pre className="mt-1 font-mono text-xs whitespace-pre-wrap text-ink-soft">{testResult.error.split('\n').slice(-4).join('\n')}</pre>}
          </div>
        </div>
      )}

      {showSolution && exercise.solution && (
        <div className="animate-rise mt-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-sm font-semibold text-muted">Reference solution</span>
            <Button size="sm" variant="ghost" onClick={() => setCode(exercise.solution)}>
              Load into editor
            </Button>
          </div>
          <CodeEditor value={exercise.solution} readOnly minHeight="80px" />
        </div>
      )}
    </div>
  );
}
