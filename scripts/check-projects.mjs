// Checks every portfolio project in the same runtime the app uses (Python in Pyodide, real pytest):
//   1. the reference solution passes every step's tests (after running each "run" step's script),
//   2. each step's starter code FAILS that step's tests, so the tests are meaningful,
//   3. a reference export is written to build/project-exports/<repo>/ so CI can run it with CPython.
// Usage: npm run check:projects   (or: node scripts/check-projects.mjs [--only=id,id…] [--no-export])
// Set AIML_QUICK=1 to make training scripts take their quick path (CI does).
import { loadPyodide } from 'pyodide';
import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const only = args.find((a) => a.startsWith('--only='))?.slice('--only='.length).split(',').filter(Boolean);
const writeExports = !args.includes('--no-export');
const root = path.resolve('src/content/projects');
const cacheDir = path.resolve('node_modules/.cache/pyodide-packages');
const scratch = path.resolve('node_modules/.cache/aiml-scripts');

// The content format is TypeScript shared with the app: bundle it for Node.
fs.mkdirSync(scratch, { recursive: true });
await build({ entryPoints: ['src/content/projectFormat.ts'], bundle: true, format: 'esm', platform: 'node', outfile: path.join(scratch, 'projectFormat.mjs'), logLevel: 'silent' });
const fmt = await import(pathToFileURL(path.join(scratch, 'projectFormat.mjs')).href);

function walk(dir, base = dir) {
  if (!fs.existsSync(dir)) return {};
  const out = {};
  for (const d of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, d.name);
    if (d.isDirectory()) Object.assign(out, walk(full, base));
    else if (d.name !== '.DS_Store') out[path.relative(base, full).split(path.sep).join('/')] = fs.readFileSync(full, 'utf8');
  }
  return out;
}

function loadProject(dir) {
  const issues = [];
  const pdir = path.join(root, dir);
  const meta = fmt.parseProjectMeta(fs.readFileSync(path.join(pdir, 'project.md'), 'utf8'), dir, issues);
  const stepFiles = fs.readdirSync(path.join(pdir, 'steps')).filter((f) => f.endsWith('.md')).sort();
  const steps = stepFiles.map((f, i) => fmt.parseStep(fs.readFileSync(path.join(pdir, 'steps', f), 'utf8'), f, i, `projects/${dir}/steps/${f}`, issues));
  const project = { ...meta, steps, given: walk(path.join(pdir, 'given')) };
  const data = Object.fromEntries(Object.entries(walk(path.join(pdir, 'data'))).map(([k, v]) => [`data/${k}`, v]));
  return { project, issues, data, reference: walk(path.join(pdir, 'reference')), exportTemplates: walk(path.join(pdir, 'export')) };
}

/**
 * The corpus "Ask the Docs" builds from the app's own lessons: the ones AIMLify launched with, which its
 * labelled questions were written for (mirrors ASK_THE_DOCS_CORPUS_VERSION in src/content/projects.ts).
 */
function generatedData(project) {
  if (project.id !== 'ask-the-docs') return {};
  const lessonsRoot = path.resolve('src/content/lessons');
  const out = {};
  for (const [rel, text] of Object.entries(walk(lessonsRoot))) {
    if (!rel.endsWith('.md')) continue;
    const front = text.match(/^---\r?\n([\s\S]*?)\r?\n---/)?.[1] ?? '';
    if ((front.match(/^added:\s*(\S+)/m)?.[1] ?? '0.1.0') !== '0.1.0') continue;
    const [track, mod, file] = rel.split('/');
    const id = (text.match(/^id:\s*(\S+)/m)?.[1] ?? file.replace(/^\d+-/, '').replace(/\.md$/, '')).trim();
    out[`data/lessons/${track}/${mod}/${id}.md`] = text;
  }
  return out;
}

let py = null;
async function python() {
  if (py) return py;
  fs.mkdirSync(cacheDir, { recursive: true });
  py = await loadPyodide({ packageCacheDir: cacheDir, env: { AIML_QUICK: process.env.AIML_QUICK ?? '' } });
  await py.loadPackage(['numpy', 'pytest'], { messageCallback: () => {} });
  // The same warning filters as the app's worker (Pyodide's matplotlib warns about float sizes).
  py.runPython("import warnings, os\nos.environ['MPLBACKEND'] = 'Agg'\nwarnings.filterwarnings('ignore', message=r'The (x|y|width|height) parameter as float')");
  py.runPython(fs.readFileSync('src/workers/project_runner.py', 'utf8'));
  return py;
}

async function call(name, ...args) {
  const p = await python();
  const fn = p.globals.get(name);
  const converted = args.map((a) => (typeof a === 'object' && a !== null ? p.toPy(a) : a));
  try {
    return fn(...converted);
  } finally {
    converted.forEach((c) => c?.destroy?.());
    fn.destroy();
  }
}

async function prepare(files) {
  const p = await python();
  const sources = Object.entries(files).filter(([k]) => k.endsWith('.py')).map(([, v]) => v).join('\n');
  await p.loadPackagesFromImports(sources, { messageCallback: () => {} });
  await call('_am_ws_write', files);
}

async function runTests(files, targets) {
  await prepare(files);
  return JSON.parse(await call('_am_ws_test', targets));
}

async function runScript(files, target) {
  await prepare(files);
  const error = await call('_am_ws_run', target);
  const produced = JSON.parse(await call('_am_ws_results'));
  return { error, produced };
}

const summarize = (report) => report.results.filter((r) => r.outcome !== 'passed').map((r) => `${r.name}: ${r.message.split('\n').slice(-3).join(' | ')}`).join('\n        ');

const dirs = fs.readdirSync(root).filter((d) => fs.existsSync(path.join(root, d, 'project.md'))).sort();
const loaded = Object.fromEntries(dirs.map((d) => [d, loadProject(d)]));
const byId = Object.fromEntries(Object.values(loaded).map((l) => [l.project.id, l]));
let failures = 0;
let checked = 0;
const fail = (msg) => {
  failures++;
  console.log(`FAIL  ${msg}`);
};

for (const dir of dirs) {
  const { project, issues, data, reference, exportTemplates } = loaded[dir];
  if (only && !only.includes(project.id)) continue;
  checked++;
  console.log(`\n=== ${project.title} (${project.id}): ${project.steps.length} steps`);
  for (const i of issues) fail(`${i.file}: ${i.message}`);
  const sectionNames = ['prompt', 'starter', 'hint', 'tests'];
  for (const step of project.steps) {
    const text = fs.readFileSync(path.join(root, dir, 'steps', fs.readdirSync(path.join(root, dir, 'steps')).sort()[step.index]), 'utf8');
    const stray = [...text.matchAll(/^---\s*([a-z][\w-]*)\s*$/gim)].map((m) => m[1].toLowerCase()).filter((n) => !sectionNames.includes(n));
    if (stray.length) fail(`${project.id}/${step.id}: a line "--- ${stray[0]}" starts an unknown section (inside a code sample?)`);
  }
  const editable = [...new Set(project.steps.map((s) => s.file))];
  for (const f of editable) if (!(f in reference)) fail(`${project.id}: no reference for ${f}`);
  const dep = project.requires ? byId[project.requires] : null;
  if (project.requires && !dep) fail(`${project.id}: requires unknown project ${project.requires}`);
  const depFiles = dep ? { ...dep.project.given, ...dep.reference } : {};
  const base = { ...data, ...generatedData(project), ...depFiles, ...project.given };
  const tests = fmt.testFiles(project);
  let results = {};
  const started = Date.now();

  // 1. Reference: run each step's script in order, then its tests.
  for (const step of project.steps) {
    if (step.run) {
      const t0 = Date.now();
      const { error, produced } = await runScript({ ...base, ...reference, ...results }, step.run);
      if (error) fail(`${project.id}/${step.id}: reference ${step.run} raised\n        ${error.split('\n').slice(-4).join('\n        ')}`);
      results = { ...results, ...produced };
      console.log(`      ran ${step.run} (${((Date.now() - t0) / 1000).toFixed(1)}s): ${Object.keys(produced).join(', ') || 'no results'}`);
    }
    const t0 = Date.now();
    const report = await runTests({ ...base, ...reference, ...results, ...tests }, [step.testFile]);
    const n = report.results.length;
    if (report.code !== 0) fail(`${project.id}/${step.id}: reference fails its tests\n        ${summarize(report) || report.log.split('\n').slice(-8).join('\n        ')}`);
    else console.log(`PASS  ${step.id}: ${n} tests (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    if (n < 3) fail(`${project.id}/${step.id}: only ${n} tests (want at least 3)`);
  }

  // 2. Each starter must fail its own step's tests.
  for (const step of project.steps) {
    const report = await runTests({ ...base, ...reference, ...results, ...tests, [step.file]: step.starter }, [step.testFile]);
    if (report.code === 0) fail(`${project.id}/${step.id}: the starter already passes its tests`);
  }

  // 3. A reference export, for CI to test with real Python.
  if (writeExports) {
    const workspace = { ...base, ...reference, ...results };
    for (const k of Object.keys(workspace)) if (k.startsWith('data/lessons/') && project.id !== 'ask-the-docs') delete workspace[k];
    const files = fmt.buildExport(project, workspace, exportTemplates, {
      name: 'AIMLify reference',
      year: new Date().getFullYear(),
      date: new Date().toISOString().slice(0, 10),
      writeup: Object.fromEntries(project.writeup.map((w) => [w.id, `Reference write-up for ${w.title}.`])),
      results: Object.fromEntries(Object.entries(results).filter(([, v]) => !v.startsWith('b64:'))),
    });
    const out = path.resolve('build/project-exports', project.repo);
    fs.rmSync(out, { recursive: true, force: true });
    for (const [rel, value] of Object.entries(files)) {
      const full = path.join(out, rel);
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, value.startsWith('b64:') ? Buffer.from(value.slice(4), 'base64') : value);
    }
    console.log(`      export: build/project-exports/${project.repo} (${Object.keys(files).length} files)`);
  }
  console.log(`      ${project.id} took ${((Date.now() - started) / 1000).toFixed(0)}s`);
}

if (only && checked < only.length) fail(`--only matched ${checked} of ${only.length} project ids (${only.join(', ')})`);
console.log(failures ? `\n${failures} problem(s)` : '\nAll projects OK');
process.exit(failures ? 1 : 0);
