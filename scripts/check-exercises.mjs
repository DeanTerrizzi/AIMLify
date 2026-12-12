// Runs every coding exercise's reference solution against its tests in the same runtime the app uses
// (Python in Pyodide, with NumPy, pandas, scikit-learn and friends loaded on demand). Also checks that the
// starter code does NOT pass, so the tests are meaningful (for AI-assisted problems, the assistant's draft).
// Usage: npm run check:exercises   (or: node scripts/check-exercises.mjs src/content [--only=id-part,...] [--verbose])
// --only keeps exercises whose id contains any of the comma-separated parts; --verbose shows why each starter fails.
import { loadPyodide } from 'pyodide';
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const only = args.find((a) => a.startsWith('--only='))?.slice('--only='.length).split(',').filter(Boolean);
const verbose = args.includes('--verbose');
const root = args.find((a) => !a.startsWith('--')) ?? 'src/content';
// Packages fetched from the CDN are cached here, so repeated local runs don't download them again.
const cacheDir = path.resolve('node_modules/.cache/pyodide-packages');

// Portfolio projects have their own checker (check-projects.mjs); their test data can contain sample
// :::exercise blocks that aren't real exercises.
function walk(dir) {
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .flatMap((d) => (d.isDirectory() ? (d.name === 'projects' ? [] : walk(path.join(dir, d.name))) : d.name.endsWith('.md') ? [path.join(dir, d.name)] : []));
}

function sections(text) {
  const out = {};
  let cur = null;
  const header = {};
  for (const line of text.split('\n')) {
    const m = line.match(/^---\s*([a-z][\w-]*)\s*$/i);
    if (m) {
      cur = m[1].toLowerCase();
      out[cur] = [];
      continue;
    }
    if (cur) out[cur].push(line);
    else {
      const h = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
      if (h) header[h[1].toLowerCase()] = h[2].trim();
    }
  }
  for (const k of Object.keys(out)) out[k] = out[k].join('\n').trim();
  return { header, out };
}

function extract(file) {
  const text = fs.readFileSync(file, 'utf8');
  const blocks = [];
  const re = /^:::(exercise|problem)\s*$([\s\S]*?)^:::\s*$/gm;
  let m;
  while ((m = re.exec(text))) {
    const { header, out } = sections(m[2]);
    if (m[1] === 'exercise') blocks.push({ id: header.id, file, starter: out.starter ?? '', solution: out.solution ?? '', tests: out.tests ?? '' });
    else {
      // AI-assisted problems start from the assistant's buggy draft, which must fail the tests too.
      const starter = out.assistant ?? out.starter;
      if (starter !== undefined && out.tests) blocks.push({ id: header.id, file, starter, solution: out.reference ?? '', tests: out.tests });
    }
  }
  return blocks;
}

let py = null;
async function runPython(ex, code) {
  if (!py) {
    fs.mkdirSync(cacheDir, { recursive: true });
    py = await loadPyodide({ packageCacheDir: cacheDir });
    await py.loadPackage(['numpy', 'pandas'], { messageCallback: () => {} });
  }
  const ns = py.globals.get('dict')();
  try {
    await py.loadPackagesFromImports(code + '\n' + ex.tests, { messageCallback: () => {} });
    await py.runPythonAsync(code, { globals: ns });
    await py.runPythonAsync(ex.tests, { globals: ns });
    return null;
  } catch (e) {
    return String(e.message ?? e).split('\n').slice(-3).join(' | ');
  } finally {
    ns.destroy();
  }
}

const exercises = walk(root).flatMap(extract).filter((e) => !only || only.some((part) => e.id.includes(part)));
console.log(`Found ${exercises.length} exercises`);
let failures = 0;
for (const ex of exercises) {
  const started = Date.now();
  const solErr = ex.solution ? await runPython(ex, ex.solution) : 'no reference solution';
  const starterErr = await runPython(ex, ex.starter);
  const ok = solErr === null && starterErr !== null;
  if (!ok) failures++;
  const secs = ((Date.now() - started) / 1000).toFixed(1);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${ex.id} (${secs}s)${solErr ? `\n      solution failed: ${solErr}` : ''}${starterErr === null ? '\n      WARNING: starter code already passes the tests' : verbose ? `\n      starter fails with: ${starterErr}` : ''}`);
}
console.log(failures ? `\n${failures} problem(s)` : '\nAll exercises OK');
process.exit(failures ? 1 : 0);
