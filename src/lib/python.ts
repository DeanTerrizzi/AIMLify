import { useSyncExternalStore } from 'react';
import { runtimeSaved } from './pythonPackages';
import { isWebVersion } from './web';

export type PythonStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface RunResult {
  ok: boolean;
  phase: 'load' | 'code' | 'tests' | 'timeout' | 'stopped';
  error?: string;
  ms?: number;
  output: string;
  /** Base64 PNGs of matplotlib figures the program created. */
  figures?: string[];
  /** Project runs with pytest: one entry per test. */
  tests?: TestOutcome[];
  /** Project runs: files written under results/ (text, or "b64:" + base64 for binary). */
  files?: Record<string, string>;
}

export interface TestOutcome {
  name: string;
  outcome: 'passed' | 'failed' | 'skipped';
  message: string;
  seconds: number;
}

interface Pending {
  resolve(r: RunResult): void;
  onOutput?(text: string, stream: 'stdout' | 'stderr'): void;
  output: string;
  figures: string[];
  timeoutMs: number;
  timer?: ReturnType<typeof setTimeout>;
}

type WorkerMsg =
  | { type: 'status'; status: PythonStatus; detail?: string }
  | { type: 'out'; id: number; stream: 'stdout' | 'stderr'; text: string }
  | { type: 'started'; id: number }
  | { type: 'figures'; id: number; images: string[] }
  | { type: 'result'; id: number; ok: boolean; phase: RunResult['phase']; error?: string; ms?: number; tests?: TestOutcome[]; files?: Record<string, string> };

/** The Python runtime ships inside the app, in python/ next to index.html. */
const runtimeUrl = () => new URL('python/', document.baseURI).href;

class PythonRuntime {
  private worker: Worker | null = null;
  private listeners = new Set<() => void>();
  private pending = new Map<number, Pending>();
  private nextId = 1;
  snapshot: { status: PythonStatus; detail: string } = { status: 'idle', detail: '' };

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };

  private set(status: PythonStatus, detail = '') {
    this.snapshot = { status, detail };
    this.listeners.forEach((f) => f());
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL('../workers/python.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<WorkerMsg>) => this.onMessage(e.data);
    w.onerror = () => this.set('error', 'The Python worker crashed. Try again.');
    w.postMessage({ type: 'setup', base: runtimeUrl(), web: isWebVersion });
    this.worker = w;
    return w;
  }

  /**
   * There's code on the page: start Python in the background, so it's ready by the time the learner runs something.
   * The browser version has to download it the first time, so there it waits until they start on the code (warmUp).
   */
  async prepare() {
    if (!isWebVersion || (await runtimeSaved(runtimeUrl()))) this.warmUp();
  }

  warmUp() {
    if (this.snapshot.status === 'error') {
      // Start afresh: browsers can remember that a file didn't load and not ask for it again.
      this.worker?.terminate();
      this.worker = null;
    }
    if (this.snapshot.status === 'idle' || this.snapshot.status === 'error') {
      this.set('loading', 'Starting Python…');
      this.ensureWorker().postMessage({ type: 'init' });
    }
  }

  run(code: string, opts: { tests?: string; onOutput?: Pending['onOutput']; timeoutMs?: number } = {}): Promise<RunResult> {
    this.warmUp();
    const id = this.nextId++;
    return new Promise((resolve) => {
      this.pending.set(id, { resolve, onOutput: opts.onOutput, output: '', figures: [], timeoutMs: opts.timeoutMs ?? 20000 });
      this.ensureWorker().postMessage({ type: 'run', id, code, tests: opts.tests });
    });
  }

  /**
   * Run a multi-file project: either its pytest files (`mode: 'test'`) or one script (`mode: 'run'`).
   * `files` maps workspace paths to contents; binary values are "b64:" + base64.
   */
  runProject(files: Record<string, string>, opts: { mode: 'test' | 'run'; target: string | string[]; onOutput?: Pending['onOutput']; timeoutMs?: number }): Promise<RunResult> {
    this.warmUp();
    const id = this.nextId++;
    const target = Array.isArray(opts.target) ? opts.target : [opts.target];
    return new Promise((resolve) => {
      this.pending.set(id, { resolve, onOutput: opts.onOutput, output: '', figures: [], timeoutMs: opts.timeoutMs ?? 120_000 });
      this.ensureWorker().postMessage({ type: 'project', id, files, mode: opts.mode, target });
    });
  }

  /** Kill the running program (and the worker — it is restarted on the next run). */
  stop(reason: 'timeout' | 'stopped' = 'stopped') {
    this.worker?.terminate();
    this.worker = null;
    for (const p of this.pending.values()) {
      clearTimeout(p.timer);
      p.resolve({
        ok: false,
        phase: reason,
        error: reason === 'timeout' ? 'Your code ran for too long (an infinite loop?). Python was restarted.' : 'Execution stopped. Python was restarted.',
        output: p.output,
      });
    }
    this.pending.clear();
    this.set('idle');
  }

  private onMessage(m: WorkerMsg) {
    switch (m.type) {
      case 'status':
        this.set(m.status, m.detail);
        break;
      case 'out': {
        const p = this.pending.get(m.id);
        if (p) {
          p.output += `${m.text}\n`;
          p.onOutput?.(`${m.text}\n`, m.stream);
        }
        break;
      }
      case 'figures': {
        const p = this.pending.get(m.id);
        if (p) p.figures.push(...m.images);
        break;
      }
      case 'started': {
        const p = this.pending.get(m.id);
        if (p) p.timer = setTimeout(() => this.stop('timeout'), p.timeoutMs);
        break;
      }
      case 'result': {
        const p = this.pending.get(m.id);
        if (!p) break;
        clearTimeout(p.timer);
        this.pending.delete(m.id);
        p.resolve({ ok: m.ok, phase: m.phase, error: m.error, ms: m.ms, output: p.output, figures: p.figures, tests: m.tests, files: m.files });
        break;
      }
    }
  }
}

export const python = new PythonRuntime();

export function usePythonStatus() {
  return useSyncExternalStore(python.subscribe, () => python.snapshot);
}
