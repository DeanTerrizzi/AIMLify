// Works out which Python packages the app needs and writes src/lib/python-packages.json:
//   bundled   shipped inside the app, so Python and NumPy work without a connection
//   extra     everything else the lessons, problems and projects import (with their dependencies); these
//             are downloaded on first use, or all at once from Settings, and kept on the device
// Run it after upgrading Pyodide or when content starts importing a new package: node scripts/python-packages.mjs
// tests/python-packages.test.ts fails when the list is out of date.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const lock = JSON.parse(fs.readFileSync(path.join(root, 'node_modules/pyodide/pyodide-lock.json'), 'utf8'));
const { version } = JSON.parse(fs.readFileSync(path.join(root, 'node_modules/pyodide/package.json'), 'utf8'));
const cacheDir = path.join(root, 'node_modules/.cache/pyodide-packages');
const BUNDLED = ['numpy'];

const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((d) => (d.isDirectory() ? walk(path.join(dir, d.name)) : [path.join(dir, d.name)]));
const byImport = Object.fromEntries(Object.entries(lock.packages).flatMap(([name, p]) => p.imports.map((i) => [i, name])));

const wanted = new Set(BUNDLED);
for (const file of walk(path.join(root, 'src/content'))) {
  // Files under export/ go into the learner's repository and run in ordinary Python, never in the app.
  if (!/\.(md|py)$/.test(file) || file.split(path.sep).includes('export')) continue;
  for (const [, name] of fs.readFileSync(file, 'utf8').matchAll(/^\s*(?:from|import)\s+([A-Za-z_]\w*)/gm)) if (byImport[name]) wanted.add(byImport[name]);
}
const closure = new Set();
const add = (name) => {
  if (closure.has(name)) return;
  closure.add(name);
  for (const dep of lock.packages[name].depends) add(lock.packages[dep] ? dep : dep.toLowerCase().replaceAll('_', '-'));
};
[...wanted].sort().forEach(add);

async function size(p) {
  const cached = path.join(cacheDir, p.file_name);
  if (!fs.existsSync(cached)) {
    const res = await fetch(`https://cdn.jsdelivr.net/pyodide/v${version}/full/${p.file_name}`);
    if (!res.ok) throw new Error(`${p.file_name}: HTTP ${res.status}`);
    const bytes = Buffer.from(await res.arrayBuffer());
    if (createHash('sha256').update(bytes).digest('hex') !== p.sha256) throw new Error(`${p.file_name}: wrong checksum`);
    fs.mkdirSync(cacheDir, { recursive: true });
    fs.writeFileSync(cached, bytes);
  }
  return fs.statSync(cached).size;
}
const entries = await Promise.all(
  [...closure].sort().map(async (name) => {
    const p = lock.packages[name];
    // Import names are only needed for packages that code imports itself, to name them in messages.
    return { name: p.name, ...(wanted.has(name) ? { imports: p.imports } : {}), file: p.file_name, bytes: await size(p), sha256: p.sha256 };
  }),
);
const isBundled = (e) => BUNDLED.includes(e.name);
const out = { pyodide: version, bundled: entries.filter(isBundled), extra: entries.filter((e) => !isBundled(e)) };
fs.writeFileSync(path.join(root, 'src/lib/python-packages.json'), `${JSON.stringify(out, null, 2)}\n`);
const mb = (list) => (list.reduce((n, e) => n + e.bytes, 0) / 1e6).toFixed(1);
console.log(`Pyodide ${version}: ${out.bundled.length} bundled (${mb(out.bundled)} MB), ${out.extra.length} extra (${mb(out.extra)} MB)`);
