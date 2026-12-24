/**
 * Vite plugin that ships the Python runtime inside the app, under python/, so code runs without a connection:
 *
 *   pyodide.js, pyodide.asm.js, pyodide.asm.wasm, python_stdlib.zip, pyodide-lock.json   from the pyodide npm package
 *   numpy-….whl                                                                         from Pyodide's CDN
 *
 * The two modules are renamed from .mjs to .js because iOS's app server doesn't give .mjs files a JavaScript
 * content type. Wheels are cached in node_modules/.cache/pyodide-packages (shared with the check scripts) and
 * their checksums are verified against Pyodide's lock file.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';
import packages from './src/lib/python-packages.json' with { type: 'json' };

const root = import.meta.dirname;
const pyodideDir = path.join(root, 'node_modules/pyodide');
const cacheDir = path.join(root, 'node_modules/.cache/pyodide-packages');

const NOTICE = `AIMLify runs Python inside the app with these open-source components, unmodified apart from two
renamed files (pyodide.mjs -> pyodide.js and pyodide.asm.mjs -> pyodide.asm.js):

Pyodide ${packages.pyodide}   Mozilla Public License 2.0          https://github.com/pyodide/pyodide
CPython           Python Software Foundation License  https://github.com/python/cpython
NumPy             BSD 3-Clause                        https://github.com/numpy/numpy

The source code is available at the addresses above. NumPy's full licence text is inside its .whl file (a zip
archive), in the .dist-info/licenses folder. Other packages, such as pandas and scikit-learn, are downloaded from
Pyodide's distribution when they are first needed, each with its own licence.
`;

const RUNTIME: Record<string, string> = {
  'pyodide.js': 'pyodide.mjs',
  'pyodide.asm.js': 'pyodide.asm.mjs',
  'pyodide.asm.wasm': 'pyodide.asm.wasm',
  'python_stdlib.zip': 'python_stdlib.zip',
  'pyodide-lock.json': 'pyodide-lock.json',
};
const TYPES: Record<string, string> = { js: 'text/javascript', wasm: 'application/wasm', json: 'application/json', zip: 'application/zip', txt: 'text/plain; charset=utf-8' };

const sha256 = (data: Buffer) => createHash('sha256').update(data).digest('hex');

async function wheel(file: string, checksum: string): Promise<Buffer> {
  const cached = path.join(cacheDir, file);
  if (existsSync(cached)) {
    const data = readFileSync(cached);
    if (sha256(data) === checksum) return data;
  }
  const url = `https://cdn.jsdelivr.net/pyodide/v${packages.pyodide}/full/${file}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url}: HTTP ${res.status}`);
  const data = Buffer.from(await res.arrayBuffer());
  if (sha256(data) !== checksum) throw new Error(`${file} doesn't match its checksum`);
  mkdirSync(cacheDir, { recursive: true });
  writeFileSync(`${cached}.tmp`, data);
  renameSync(`${cached}.tmp`, cached);
  return data;
}

async function runtimeFile(name: string): Promise<Buffer | null> {
  if (name === 'LICENSES.txt') return Buffer.from(NOTICE);
  if (RUNTIME[name]) return readFileSync(path.join(pyodideDir, RUNTIME[name]));
  const pkg = packages.bundled.find((p) => p.file === name);
  return pkg ? wheel(pkg.file, pkg.sha256) : null;
}

export function pythonRuntimePlugin(): Plugin {
  const installed = (JSON.parse(readFileSync(path.join(pyodideDir, 'package.json'), 'utf8')) as { version: string }).version;
  return {
    name: 'aimlify-python-runtime',
    buildStart() {
      if (installed !== packages.pyodide) this.error(`Pyodide ${installed} is installed but the package list is for ${packages.pyodide}: run node scripts/python-packages.mjs`);
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const name = /^\/python\/([\w.+-]+)(?:\?.*)?$/.exec(req.url ?? '')?.[1];
        if (!name) return next();
        runtimeFile(name)
          .then((data) => {
            if (!data) return next();
            res.setHeader('Content-Type', TYPES[name.split('.').pop() ?? ''] ?? 'application/octet-stream');
            res.end(data);
          })
          .catch(next);
      });
    },
    async generateBundle() {
      for (const name of [...Object.keys(RUNTIME), 'LICENSES.txt', ...packages.bundled.map((p) => p.file)]) {
        const source = await runtimeFile(name);
        if (source) this.emitFile({ type: 'asset', fileName: `python/${name}`, source });
      }
    },
  };
}
