import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { BUNDLED_PACKAGES, EXTRA_PACKAGES, integrityOf, PYODIDE_VERSION } from '@/lib/pythonPackages';

const root = path.resolve(import.meta.dirname, '..');
const read = (p: string) => readFileSync(path.join(root, p), 'utf8');
type Lock = { packages: Record<string, { name: string; file_name: string; sha256: string; imports: string[]; depends: string[] }> };
const lock = JSON.parse(read('node_modules/pyodide/pyodide-lock.json')) as Lock;
const listed = [...BUNDLED_PACKAGES, ...EXTRA_PACKAGES];

function walk(dir: string): string[] {
  return readdirSync(path.join(root, dir), { withFileTypes: true }).flatMap((d) => (d.isDirectory() ? walk(`${dir}/${d.name}`) : [`${dir}/${d.name}`]));
}

describe('python packages kept on the device', () => {
  it('match the installed Pyodide', () => {
    expect(PYODIDE_VERSION).toBe((JSON.parse(read('node_modules/pyodide/package.json')) as { version: string }).version);
    const byFile = new Map(Object.values(lock.packages).map((p) => [p.file_name, p]));
    for (const p of listed) expect(byFile.get(p.file)?.sha256, p.file).toBe(p.sha256);
  });

  it('cover every package the content imports, and what those packages need', () => {
    const files = new Set(listed.map((p) => p.file));
    const byImport = new Map(Object.values(lock.packages).flatMap((p) => p.imports.map((i) => [i, p] as const)));
    const missing = new Set<string>();
    for (const f of walk('src/content')) {
      if (!/\.(md|py)$/.test(f) || f.includes('/export/')) continue;
      for (const [, name] of read(f).matchAll(/^\s*(?:from|import)\s+([A-Za-z_]\w*)/gm)) {
        const p = byImport.get(name);
        if (p && !files.has(p.file_name)) missing.add(`${f} imports ${name}`);
      }
    }
    expect([...missing], 'run node scripts/python-packages.mjs').toEqual([]);
    const names = new Set(listed.map((p) => p.name.toLowerCase()));
    for (const p of Object.values(lock.packages)) {
      if (!files.has(p.file_name)) continue;
      for (const d of p.depends) expect(names.has(d.toLowerCase().replaceAll('_', '-')), `${p.name} needs ${d}`).toBe(true);
    }
  });

  it('ships NumPy inside the app', () => {
    expect(BUNDLED_PACKAGES.map((p) => p.name)).toEqual(['numpy']);
  });

  it('turns checksums into the form fetch verifies', () => {
    // SHA-256 of the empty string.
    expect(integrityOf('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')).toBe('sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=');
  });
});
