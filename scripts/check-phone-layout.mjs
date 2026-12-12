// Opens every lesson, project page and project step at phone size (390 × 844) in the built app and reports
// display formulas that are still wider than the column after the Markdown component's shrink-to-fit (they
// would need sideways scrolling), plus wide tables in lessons (informational: tables scroll sideways by design).
// Uses the screenshot tour's throwaway profile, so your real progress is untouched.
// Usage: npm run check:phone   — runs a production build first.
import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');
const root = path.resolve(import.meta.dirname, '..');

const ids = [];
const walk = (dir) => {
  for (const name of readdirSync(dir).sort()) {
    const p = path.join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (name.endsWith('.md')) {
      const m = /^id:\s*(\S+)/m.exec(readFileSync(p, 'utf8'));
      if (m) ids.push(m[1]);
    }
  }
};
walk(path.join(root, 'src/content/lessons'));

// Project intros and step prompts: '#/projects/<id>' and '#/projects/<id>/step/<step>'.
const pages = [];
const projectsDir = path.join(root, 'src/content/projects');
const frontId = (file) => /^id:\s*(\S+)/m.exec(readFileSync(file, 'utf8'))?.[1];
for (const dir of readdirSync(projectsDir).sort()) {
  const intro = path.join(projectsDir, dir, 'project.md');
  if (!statSync(path.join(projectsDir, dir)).isDirectory() || !statSync(intro, { throwIfNoEntry: false })) continue;
  const id = frontId(intro);
  pages.push('/projects/' + id);
  const stepsDir = path.join(projectsDir, dir, 'steps');
  for (const name of statSync(stepsDir, { throwIfNoEntry: false }) ? readdirSync(stepsDir).sort() : [])
    if (name.endsWith('.md')) pages.push('/projects/' + id + '/step/' + frontId(path.join(stepsDir, name)));
}

// Runs inside the app. Waits for each lesson's body to load and its formulas to be fitted, then measures.
const probe = `
const ids = ${JSON.stringify(ids)};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const wide = (el) => el.scrollWidth > el.clientWidth + 2;
const tex = (el) => (el.querySelector('annotation')?.textContent ?? '').replace(/\\s+/g, ' ').slice(0, 160);
for (const id of ids) {
  location.hash = '#/lesson/' + id;
  for (let i = 0; i < 80; i++) {
    await sleep(50);
    if (document.querySelector('h1') && !document.querySelector('[aria-busy=true]') && document.querySelector('article p')) break;
  }
  await sleep(250);
  for (const el of document.querySelectorAll('article .katex-display'))
    if (wide(el)) console.warn('[layout] math ' + id + ' ' + el.scrollWidth + '>' + el.clientWidth + ' ' + tex(el));
  for (const el of document.querySelectorAll('article table'))
    if (wide(el.parentElement) || wide(el)) console.warn('[layout] table ' + id + ' ' + el.parentElement.scrollWidth + '>' + el.parentElement.clientWidth);
}
const pages = ${JSON.stringify(pages)};
let skipped = 0;
for (const page of pages) {
  location.hash = '#' + page;
  for (let i = 0; i < 80; i++) {
    await sleep(50);
    if (document.querySelector('h1') && !document.querySelector('[aria-busy=true]')) break;
  }
  await sleep(250);
  // A step of a project whose prerequisite isn't done redirects to the project page.
  if (location.hash !== '#' + page) { skipped++; continue; }
  for (const el of document.querySelectorAll('.katex-display'))
    if (wide(el)) console.warn('[layout] math ' + page + ' ' + el.scrollWidth + '>' + el.clientWidth + ' ' + tex(el));
}
console.warn('[layout] skipped ' + skipped);
console.warn('[layout] done ' + ids.length);
`;

const outDir = mkdtempSync(path.join(os.tmpdir(), 'aimlify-phone-'));
const env = {
  ...process.env,
  AIML_SCREENSHOT_DIR: outDir,
  AIML_VIEWPORT: '390x844',
  AIML_TOUCH: '1',
  AIML_SHOTS: JSON.stringify([{ name: 'phone-layout', hash: '#/', wait: 500, js: probe }]),
};
const child = spawn(electronBinary, ['.'], { cwd: root, env, stdio: ['ignore', 'pipe', 'inherit'] });
let buffer = '';
const math = [];
const tables = [];
let finished = false;
let skippedPages = 0;
child.stdout.on('data', (chunk) => {
  buffer += chunk;
  const lines = buffer.split('\n');
  buffer = lines.pop() ?? '';
  for (const line of lines) {
    const m = /\[layout\] (math|table|skipped|done) (.*)$/.exec(line);
    if (!m) continue;
    if (m[1] === 'math') math.push(m[2]);
    else if (m[1] === 'skipped') skippedPages = Number(m[2]);
    else if (m[1] === 'table') tables.push(m[2]);
    else finished = true;
  }
});
child.on('exit', () => {
  rmSync(outDir, { recursive: true, force: true });
  if (!finished) {
    console.error('The layout check did not finish (is the app built? run `npm run build`).');
    process.exit(1);
  }
  const locked = skippedPages ? ` (${skippedPages} locked behind a prerequisite project, skipped)` : '';
  console.log(`Checked ${ids.length} lessons and ${pages.length} project pages${locked} at 390 × 844.`);
  if (tables.length) console.log(`\n${tables.length} tables scroll sideways (fine, but keep them narrow where you can):\n  ${tables.join('\n  ')}`);
  if (math.length) {
    console.log(`\n${math.length} display formulas are too wide even at the smallest size; split them with aligned or move side conditions into the text:\n  ${math.join('\n  ')}`);
    process.exit(1);
  }
  console.log('\nEvery display formula fits.');
});
