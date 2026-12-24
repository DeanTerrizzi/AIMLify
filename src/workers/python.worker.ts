/// <reference lib="webworker" />
import { BUNDLED_PACKAGES, EXTRA_PACKAGES, PACKAGE_URL, prunePackages, readPackage, runtimeSaved, savePackage } from '@/lib/pythonPackages';
import projectRunner from './project_runner.py?raw';
/* Runs Python (Pyodide) off the main thread so the UI never freezes. */

type InMsg =
  | { type: 'setup'; base: string; web: boolean }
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

/** Address of the app's python/ folder (see python-plugin.mts); the page sends it before anything else. */
let base = '';
/** The browser version downloads that folder the first time (web/sw.js then keeps it); the apps contain it. */
let web = false;

/**
 * Packages come from the app itself (NumPy), then from this device, then from the internet, in which case they
 * are kept for next time. Pyodide fetches packages with `fetch`, so this is the one place that decides.
 */
const network = self.fetch.bind(self);
let missing: string[] = [];
const packageName = (file: string) => EXTRA_PACKAGES.find((p) => p.file === file)?.name ?? file.split('-')[0].replaceAll('_', '-');

self.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
  const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  if (!url.startsWith(PACKAGE_URL)) return network(input, init);
  const file = url.slice(PACKAGE_URL.length);
  if (BUNDLED_PACKAGES.some((p) => p.file === file)) return network(base + file, init);
  const saved = await readPackage(file);
  if (saved) return new Response(saved);
  post({ type: 'status', status: 'loading', detail: `Downloading ${packageName(file)} (first time only)…` });
  try {
    const res = await network(input, init);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.arrayBuffer();
    await savePackage(file, data);
    return new Response(data);
  } catch (err) {
    missing.push(packageName(file));
    throw err;
  }
};

/**
 * Load the packages that some code imports. Returns a message if one of them isn't on this device and couldn't be
 * downloaded, and null otherwise (an unknown module simply raises ImportError when the code runs).
 */
async function loadImports(instance: any, source: string): Promise<string | null> {
  missing = [];
  let announced = false;
  try {
    await instance.loadPackagesFromImports(source, {
      messageCallback: (msg: string) => {
        // e.g. "Loading matplotlib, pillow…": shown as status, never as program output.
        if (!/^Loading/.test(msg)) return;
        announced = true;
        post({ type: 'status', status: 'loading', detail: msg.length > 60 ? 'Loading Python packages…' : `${msg}…` });
      },
      errorCallback: () => undefined,
    });
  } catch {
    /* reported through `missing`, or as an ImportError */
  }
  if (announced) post({ type: 'status', status: 'ready', detail: `Python ${instance.version ?? ''}`.trim() });
  if (!missing.length) return null;
  // Name the packages the code asked for, not the ones that they need in turn.
  const asked = EXTRA_PACKAGES.filter((p) => missing.includes(p.name) && p.imports?.some((i) => new RegExp(`^\\s*(?:from|import)\\s+${i}\\b`, 'm').test(source))).map((p) => p.name);
  const names = asked.length ? asked : [...new Set(missing)];
  const list = names.length === 1 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;
  return `This code needs ${list}, which ${names.length === 1 ? 'isn’t' : 'aren’t'} on this device yet. Connect to the internet and run it again: the download is kept, so it’s only needed once. You can also download every package from Settings.`;
}

async function getPyodide(): Promise<any> {
  if (py) return py;
  loading ??= (async () => {
    post({ type: 'status', status: 'loading', detail: web && !(await runtimeSaved(base)) ? 'Downloading Python (first time only)…' : 'Starting Python…' });
    const [{ loadPyodide }, { default: createPyodideModule }] = await Promise.all([
      import(/* @vite-ignore */ `${base}pyodide.js`),
      import(/* @vite-ignore */ `${base}pyodide.asm.js`),
    ]);
    const instance = await loadPyodide({ indexURL: base, packageBaseUrl: PACKAGE_URL, createPyodideModule });
    instance.setStdout({ batched: (s: string) => post({ type: 'out', id: activeId, stream: 'stdout', text: s }) });
    instance.setStderr({ batched: (s: string) => post({ type: 'out', id: activeId, stream: 'stderr', text: s }) });
    instance.runPython(SETUP);
    await instance.loadPackage('numpy', { messageCallback: () => undefined });
    py = instance;
    void prunePackages();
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

/** Python ships with the apps, so there this means that its files are damaged or the device ran out of memory. */
function failedToStart(id?: number) {
  post({ type: 'status', status: 'error', detail: 'Python couldn’t start' });
  const advice = web ? 'Check your internet connection and try again. If that doesn’t help, reload the page.' : 'Close other apps and try again. If that doesn’t help, reinstall AIMLify (export your progress first).';
  if (id !== undefined) post({ type: 'result', id, ok: false, phase: 'load', error: `Python couldn’t start. ${advice}` });
}

async function run(id: number, code: string, tests?: string) {
  activeId = id;
  const t0 = performance.now();
  let instance: any;
  try {
    instance = await getPyodide();
  } catch {
    failedToStart(id);
    return;
  }
  const problem = await loadImports(instance, `${code}\n${tests ?? ''}`);
  if (problem) {
    post({ type: 'result', id, ok: false, phase: 'load', error: problem });
    return;
  }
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

async function runProject(msg: Extract<InMsg, { type: 'project' }>) {
  const { id, files, mode, target } = msg;
  activeId = id;
  const t0 = performance.now();
  let instance: any;
  try {
    instance = await getPyodide();
  } catch {
    failedToStart(id);
    return;
  }
  const sources = Object.entries(files)
    .filter(([p]) => p.endsWith('.py'))
    .map(([, v]) => v)
    .join('\n');
  const problem = await loadImports(instance, `${sources}\n${mode === 'test' ? 'import pytest' : ''}`);
  if (problem) {
    post({ type: 'result', id, ok: false, phase: 'load', error: problem });
    return;
  }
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
  if (msg.type === 'setup') {
    base = msg.base;
    web = msg.web;
  } else if (msg.type === 'init') {
    getPyodide().catch(() => failedToStart());
  } else if (msg.type === 'run') {
    void run(msg.id, msg.code, msg.tests);
  } else if (msg.type === 'project') {
    void runProject(msg);
  }
};
