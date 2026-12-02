/// <reference lib="webworker" />
import projectRunner from './project_runner.py?raw';
/* Runs Python (Pyodide + NumPy/pandas) off the main thread so the UI never freezes. */

const PYODIDE_VERSION = '314.0.8';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

type InMsg =
  | { type: 'init' }
  | { type: 'run'; id: number; code: string; tests?: string }
  | { type: 'project'; id: number; files: Record<string, string>; mode: 'test' | 'run'; target: string[] };

/**
 * Multi-file projects: the learner's files are written to a fresh folder, run with real pytest (the same
 * runner their exported repository uses) or as a script, and anything written to results/ is sent back.
 * Values in `files` starting with "b64:" are binary (base64); everything else is UTF-8 text.
 */
const PROJECT_SETUP = projectRunner;

/** Runs once after start-up: headless matplotlib plus a helper that turns open figures into PNGs. */
const SETUP = `
import os, warnings
os.environ['MPLBACKEND'] = 'Agg'
warnings.filterwarnings('ignore', message='.*non-interactive.*')
warnings.filterwarnings('ignore', message=r'The (x|y|width|height) parameter as float')

def _am_capture_figures(limit=6):
    import sys
    if 'matplotlib.pyplot' not in sys.modules:
        return []
    import io, base64
    import matplotlib.pyplot as plt
    images = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for num in plt.get_fignums()[:limit]:
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor='white')
            images.append(base64.b64encode(buf.getvalue()).decode('ascii'))
    plt.close('all')
    return images
`;

/** Collect any matplotlib figures the program left open (empty when matplotlib wasn't used). */
function captureFigures(instance: any, id: number) {
  try {
    const fn = instance.globals.get('_am_capture_figures');
    const proxy = fn();
    const images: string[] = proxy.toJs();
    proxy.destroy?.();
    fn.destroy?.();
    if (images.length) post({ type: 'figures', id, images });
  } catch {
    /* plotting is best-effort */
  }
}

/* eslint-disable @typescript-eslint/no-explicit-any */
let py: any = null;
let loading: Promise<any> | null = null;
let activeId = 0;

const post = (m: unknown) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);

async function getPyodide(): Promise<any> {
  if (py) return py;
  loading ??= (async () => {
    post({ type: 'status', status: 'loading', detail: 'Downloading the Python runtime (first time only)…' });
    const mod: any = await import(/* @vite-ignore */ `${INDEX_URL}pyodide.mjs`);
    const instance = await mod.loadPyodide({ indexURL: INDEX_URL });
    instance.setStdout({ batched: (s: string) => post({ type: 'out', id: activeId, stream: 'stdout', text: s }) });
    instance.setStderr({ batched: (s: string) => post({ type: 'out', id: activeId, stream: 'stderr', text: s }) });
    instance.runPython(SETUP);
    post({ type: 'status', status: 'loading', detail: 'Loading NumPy…' });
    await instance.loadPackage('numpy', { messageCallback: () => undefined });
    py = instance;
    post({ type: 'status', status: 'ready', detail: `Python ${instance.version ?? ''}`.trim() });
    return instance;
  })();
  try {
    return await loading;
  } catch (err) {
    loading = null;
    throw err;
  }
}

/** Strip Pyodide-internal frames from tracebacks so learners only see their own code. */
function cleanError(err: unknown): string {
  const msg = String((err as { message?: string })?.message ?? err);
  const out: string[] = [];
  let skipping = false;
  for (const line of msg.split('\n')) {
    if (/^\s*File "/.test(line)) {
      skipping = !/File "<(exec|your code|tests|string)>"/.test(line);
      if (!skipping) out.push(line.replace('<your code>', 'your code').replace('<tests>', 'tests'));
      continue;
    }
    if (skipping && /^\s{2,}/.test(line)) continue;
    skipping = false;
    out.push(line);
  }
  return out.join('\n').trim();
}

async function run(id: number, code: string, tests?: string) {
  activeId = id;
  const t0 = performance.now();
  let instance: any;
  try {
    instance = await getPyodide();
  } catch {
    post({ type: 'status', status: 'error', detail: 'Could not download Python. An internet connection is needed the first time.' });
    post({ type: 'result', id, ok: false, phase: 'load', error: 'Could not load the Python runtime. Check your internet connection — it is downloaded once (~15 MB) and then cached.' });
    return;
  }
  let announced = false;
  try {
    await instance.loadPackagesFromImports(`${code}\n${tests ?? ''}`, {
      messageCallback: (msg: string) => {
        // e.g. "Loading matplotlib, pillow…" — show it as status, never as program output.
        if (/^Loading/.test(msg)) {
          announced = true;
          post({ type: 'status', status: 'loading', detail: msg.length > 90 ? 'Loading Python packages (first time only)…' : `${msg} (first time only)` });
        }
      },
    });
  } catch {
    /* a missing package will surface as an ImportError below */
  }
  if (announced) post({ type: 'status', status: 'ready', detail: `Python ${instance.version ?? ''}`.trim() });
  const ns = instance.globals.get('dict')();
  post({ type: 'started', id });
  try {
    await instance.runPythonAsync(code, { globals: ns, filename: '<your code>' });
  } catch (err) {
    captureFigures(instance, id);
    post({ type: 'result', id, ok: false, phase: 'code', error: cleanError(err), ms: performance.now() - t0 });
    ns.destroy?.();
    return;
  }
  captureFigures(instance, id);
  if (tests && tests.trim()) {
    try {
      await instance.runPythonAsync(tests, { globals: ns, filename: '<tests>' });
      post({ type: 'result', id, ok: true, phase: 'tests', ms: performance.now() - t0 });
    } catch (err) {
      post({ type: 'result', id, ok: false, phase: 'tests', error: cleanError(err), ms: performance.now() - t0 });
    }
  } else {
    post({ type: 'result', id, ok: true, phase: 'code', ms: performance.now() - t0 });
  }
  ns.destroy?.();
}

let projectReady = false;

/** Load the packages a project's files import, announcing first-time downloads as status, not output. */
async function loadImports(instance: any, source: string) {
  let announced = false;
  try {
    await instance.loadPackagesFromImports(source, {
      messageCallback: (msg: string) => {
        if (/^Loading/.test(msg)) {
          announced = true;
          post({ type: 'status', status: 'loading', detail: msg.length > 90 ? 'Loading Python packages (first time only)…' : `${msg} (first time only)` });
        }
      },
    });
  } catch {
    /* a missing package will surface as an ImportError */
  }
  if (announced) post({ type: 'status', status: 'ready', detail: `Python ${instance.version ?? ''}`.trim() });
}

async function runProject(msg: Extract<InMsg, { type: 'project' }>) {
  const { id, files, mode, target } = msg;
  activeId = id;
  const t0 = performance.now();
  let instance: any;
  try {
    instance = await getPyodide();
  } catch {
    post({ type: 'status', status: 'error', detail: 'Could not download Python. An internet connection is needed the first time.' });
    post({ type: 'result', id, ok: false, phase: 'load', error: 'Could not load the Python runtime. Check your internet connection — it is downloaded once and then cached.' });
    return;
  }
  const sources = Object.entries(files)
    .filter(([p]) => p.endsWith('.py'))
    .map(([, v]) => v)
    .join('\n');
  await loadImports(instance, `${sources}\n${mode === 'test' ? 'import pytest' : ''}`);
  if (!projectReady) {
    instance.runPython(PROJECT_SETUP);
    projectReady = true;
  }
  const call = (name: string, ...args: unknown[]): string => {
    const fn = instance.globals.get(name);
    try {
      const converted = args.map((a) => (typeof a === 'object' && a !== null ? instance.toPy(a) : a));
      const out = fn(...converted);
      converted.forEach((c) => (c as { destroy?: () => void })?.destroy?.());
      return typeof out === 'string' ? out : String(out ?? '');
    } finally {
      fn.destroy?.();
    }
  };
  post({ type: 'started', id });
  try {
    call('_am_ws_write', files);
  } catch (err) {
    post({ type: 'result', id, ok: false, phase: 'code', error: cleanError(err), ms: performance.now() - t0 });
    return;
  }
  if (mode === 'run') {
    let error = '';
    try {
      error = call('_am_ws_run', target[0]);
    } catch (err) {
      error = cleanError(err);
    }
    captureFigures(instance, id);
    const produced = JSON.parse(call('_am_ws_results')) as Record<string, string>;
    post({ type: 'result', id, ok: !error, phase: 'code', error: error || undefined, ms: performance.now() - t0, files: produced });
    return;
  }
  try {
    const report = JSON.parse(call('_am_ws_test', target)) as { code: number; results: unknown[]; log: string };
    const produced = JSON.parse(call('_am_ws_results')) as Record<string, string>;
    // pytest exit codes: 0 all passed, 1 some failed, 5 no tests collected.
    const ok = report.code === 0;
    post({ type: 'result', id, ok, phase: 'tests', error: ok ? undefined : report.code === 1 ? undefined : report.log.trim().split('\n').slice(-12).join('\n'), ms: performance.now() - t0, tests: report.results, files: produced });
  } catch (err) {
    post({ type: 'result', id, ok: false, phase: 'tests', error: cleanError(err), ms: performance.now() - t0 });
  }
}

self.onmessage = (e: MessageEvent<InMsg>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    getPyodide().catch(() => post({ type: 'status', status: 'error', detail: 'Could not download Python. An internet connection is needed the first time.' }));
  } else if (msg.type === 'run') {
    void run(msg.id, msg.code, msg.tests);
  } else if (msg.type === 'project') {
    void runProject(msg);
  }
};
