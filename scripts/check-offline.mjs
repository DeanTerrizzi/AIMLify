// Drives the built desktop app without an internet connection, to check that Python really ships inside it:
//   1. offline, an exercise that uses NumPy passes
//   2. offline, an exercise that needs pandas explains what's missing instead of failing with a Python error
//   3. online, the same exercise downloads pandas and passes
//   4. offline again and after a reload, it passes from the copy kept on the device
// Uses the screenshot tour's throwaway profile, so your real progress is untouched.
// Usage: npm run check:offline   (runs a production build first)
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');
const root = path.resolve(import.meta.dirname, '..');

const { version } = JSON.parse(readFileSync(path.join(root, 'node_modules/pyodide/package.json'), 'utf8'));

/**
 * Opens the solution of the lesson's first exercise, checks it and logs what the app said. Also logs whether the
 * internet can be reached at all: without that control, a check that never really cut the connection would pass.
 */
const solve = (label) => `
const internet = await fetch('https://cdn.jsdelivr.net/pyodide/v${version}/full/package.json?' + Date.now(), { cache: 'no-store' }).then(() => 'reachable', () => 'blocked');
console.warn('[offline] ${label} internet: ' + internet);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (fn) => {
  for (let i = 0; i < 900; i++) {
    const v = fn();
    if (v) return v;
    await sleep(100);
  }
  return null;
};
const box = await until(() => document.querySelector('[data-am=exercise]'));
const button = (re) => [...box.querySelectorAll('button')].find((b) => re.test(b.textContent));
if (!button(/Load into editor/)) button(/Solution/).click();
(await until(() => button(/Load into editor/))).click();
await sleep(300);
button(/Check solution/).click();
await sleep(200);
const said = await until(() => /All tests passed|A test failed|Your code raised an error|This code needs [^.]*|Python couldn’t start/.exec(box.innerText));
console.warn('[offline] ${label}: ' + (said ? said[0] : 'no answer'));
`;

const steps = [
  { name: 'numpy-offline', lesson: 'segmentation', offline: true, expect: /All tests passed/, says: 'NumPy exercise, no connection' },
  { name: 'pandas-missing', lesson: 'pandas-data', offline: true, expect: /This code needs pandas, which isn’t on this device yet/, says: 'pandas exercise, no connection and not downloaded yet' },
  { name: 'pandas-online', lesson: 'pandas-data', offline: false, expect: /All tests passed/, says: 'pandas exercise, with a connection' },
  { name: 'pandas-kept', lesson: 'pandas-data', offline: true, reload: true, expect: /All tests passed/, says: 'pandas exercise after a restart, no connection' },
];

const outDir = mkdtempSync(path.join(os.tmpdir(), 'aimlify-offline-'));
const shots = steps.map((s) => ({ name: s.name, hash: `#/lesson/${s.lesson}`, offline: s.offline, reload: s.reload, js: solve(s.name) }));
const child = spawn(electronBinary, ['.'], {
  cwd: root,
  env: { ...process.env, AIML_SCREENSHOT_DIR: outDir, AIML_SHOTS: JSON.stringify(shots) },
  stdio: ['ignore', 'pipe', 'inherit'],
});
let output = '';
child.stdout.on('data', (chunk) => (output += chunk));
child.on('exit', () => {
  rmSync(outDir, { recursive: true, force: true });
  let failed = 0;
  for (const s of steps) {
    const said = new RegExp(`\\[offline\\] ${s.name}: (.*)`).exec(output)?.[1] ?? 'nothing (did the app start? run npm run build)';
    const internet = new RegExp(`\\[offline\\] ${s.name} internet: (.*)`).exec(output)?.[1] ?? 'unknown';
    const ok = s.expect.test(said) && internet === (s.offline ? 'blocked' : 'reachable');
    if (!ok) failed++;
    console.log(`${ok ? 'PASS' : 'FAIL'}  ${s.says}\n      internet ${internet}; the app said: ${said}`);
  }
  if (failed) console.log(`\n${output.split('\n').filter((l) => l.includes('[renderer')).slice(-15).join('\n')}`);
  process.exit(failed ? 1 : 0);
});
