// Opens every page of the built app at the size of a small phone (lessons, cheat sheets, practice problems with
// their solutions, labs, project pages and everything in the menus), and reports what doesn't fit:
//   - display formulas still wider than the column after the Markdown component's shrink-to-fit, which would
//     need sideways scrolling;
//   - formulas inside a sentence that stick out of the column, because KaTeX only breaks them after = + − and the like;
//   - other text that runs off the screen or out of a box that hides what sticks out;
//   - tips inside an empty input box that are longer than the box.
// Titles cut short with an ellipsis and wide tables in lessons (which scroll sideways) are listed for information.
// Uses the screenshot tour's throwaway profile, so your real progress is untouched.
// Usage: npm run check:phone                  — runs a production build first
//        node scripts/check-phone-layout.mjs [--width=360] [--jobs=6] [--only=part-of-an-id,...]
import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');
const root = path.resolve(import.meta.dirname, '..');
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
const width = Number(option('width', 360));
const jobs = Number(option('jobs', 6));
const only = option('only', '').split(',').filter(Boolean);

/** Every page to open: its address in the app and what to do there. */
const targets = [];
const files = (dir) =>
  readdirSync(dir)
    .sort()
    .flatMap((name) => {
      const p = path.join(dir, name);
      return statSync(p).isDirectory() ? files(p) : name.endsWith('.md') ? [p] : [];
    });
const frontId = (file) => /^id:\s*(\S+)/m.exec(readFileSync(file, 'utf8'))?.[1];
const content = path.join(root, 'src/content');

const modules = new Set();
for (const file of files(path.join(content, 'lessons'))) {
  const id = frontId(file);
  if (id) targets.push({ kind: 'lesson', name: id, hash: `#/lesson/${id}` });
  modules.add(path.basename(path.dirname(file)));
}
for (const id of modules) targets.push({ kind: 'sheet', name: `cheat sheet ${id}`, hash: `#/cheatsheet/${id}` });
for (const file of files(path.join(content, 'problems')))
  for (const [, id] of readFileSync(file, 'utf8').matchAll(/^:::problem\s*\nid:\s*(\S+)/gm)) targets.push({ kind: 'problem', name: id, hash: `#/practice/${id}` });
// Project intros and step prompts: '#/projects/<id>' and '#/projects/<id>/step/<step>'.
const projectsDir = path.join(content, 'projects');
for (const dir of readdirSync(projectsDir).sort()) {
  const intro = path.join(projectsDir, dir, 'project.md');
  if (!statSync(path.join(projectsDir, dir)).isDirectory() || !statSync(intro, { throwIfNoEntry: false })) continue;
  const id = frontId(intro);
  targets.push({ kind: 'project', name: `project ${id}`, hash: `#/projects/${id}` });
  const stepsDir = path.join(projectsDir, dir, 'steps');
  for (const name of statSync(stepsDir, { throwIfNoEntry: false }) ? readdirSync(stepsDir).sort() : [])
    if (name.endsWith('.md')) {
      const step = frontId(path.join(stepsDir, name));
      targets.push({ kind: 'project', name: `project ${id}, step ${step}`, hash: `#/projects/${id}/step/${step}` });
    }
}
// Everything else: the pages in the menus, the tracks, the labs and the exams.
const ids = (file) => [...readFileSync(path.join(root, file), 'utf8').matchAll(/^ {2,4}id: '([^']+)'/gm)].map((m) => m[1]);
const pages = ['', 'learn', 'path', 'library', 'glossary', 'notes', 'practice', 'labs', 'interview', 'exams', 'projects', 'flashcards', 'flashcards/review', 'profile', 'settings', 'whats-new'];
const drills = ['napkin-math', 'training-doctor', 'mock', 'gauntlet', 'shapes', 'coding-round', 'loop'].map((d) => `interview/${d}`);
for (const page of [...pages, ...drills]) targets.push({ kind: 'page', name: `page ${page || 'home'}`, hash: `#/${page}` });
for (const id of ids('src/content/curriculum.ts')) targets.push({ kind: 'page', name: `track ${id}`, hash: `#/learn/${id}` }, { kind: 'page', name: `exam ${id}`, hash: `#/exams/${id}` });
for (const id of ids('src/widgets/registry.ts')) targets.push({ kind: 'lab', name: `lab ${id}`, hash: `#/labs/${id}` });
const chosen = only.length ? targets.filter((t) => only.some((part) => t.name.includes(part))) : targets;

// Runs inside the app. Waits for each page's body to load and its formulas to be fitted, then measures.
const probe = (list) => `
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const wide = (el) => el.scrollWidth > el.clientWidth + 2;
const tex = (el) => (el.querySelector('annotation')?.textContent ?? '').replace(/\\s+/g, ' ').slice(0, 160);
const say = (kind, text) => console.warn('[layout] ' + kind + ' ' + text);
let skipped = 0;
for (const t of ${JSON.stringify(list)}) {
  location.hash = t.hash;
  for (let i = 0; i < 200; i++) {
    await sleep(20);
    if (document.querySelector('h1') && !document.querySelector('[aria-busy=true], main .animate-spin') && (t.kind !== 'lesson' || document.querySelector('article p'))) break;
  }
  await document.fonts.ready;
  await sleep(80);
  // A step of a project whose prerequisite isn't done redirects to the project page.
  if (location.hash !== t.hash) { skipped++; continue; }
  if (t.kind === 'problem') {
    [...document.querySelectorAll('button')].find((b) => /^(Show|Reveal) solution$/.test(b.textContent.trim()))?.click();
    await sleep(60);
  }
  for (const el of document.querySelectorAll('.katex-display'))
    if (wide(el)) say('math', t.name + ' ' + el.scrollWidth + '>' + el.clientWidth + ' ' + tex(el));
  for (const el of document.querySelectorAll('.katex')) {
    if (el.closest('.katex-display, table')) continue;
    const box = el.parentElement.closest('p, li, h1, h2, h3, h4, h5, blockquote, button, label, div').getBoundingClientRect();
    const right = Math.max(...[...el.querySelectorAll('.katex-base')].map((b) => b.getBoundingClientRect().right));
    if (box.width && right > box.right + 2) say('inline', t.name + ' ' + Math.round(right - box.right) + ' px: ' + tex(el));
  }
  const seen = new Set();
  const report = (kind, el, by) => {
    const text = (el.textContent || el.placeholder || '').trim().replace(/\\s+/g, ' ').slice(0, 90);
    if (!seen.has(kind + text)) say(kind, t.name + ' ' + Math.round(by) + ' px: ' + text);
    seen.add(kind + text);
  };
  for (const el of document.querySelectorAll('main *, header *')) {
    if (el.closest('.katex, .sr-only, svg, pre, .cm-editor')) continue;
    const box = el.matches('button, input, select, textarea, a') ? el.getBoundingClientRect() : null;
    // Its own words only: a formula inside it also has a hidden copy for screen readers, which is wider than the page.
    const rects = [...el.childNodes].flatMap((n) => {
      if (n.nodeType !== 3 || !n.data.trim()) return [];
      const range = document.createRange();
      range.selectNodeContents(n);
      return [...range.getClientRects()];
    });
    if (box?.width) rects.push(box);
    if (!rects.length) continue;
    const right = Math.max(...rects.map((r) => r.right));
    // The nearest box that ends the text: one that scrolls is fine, one that hides what sticks out isn't.
    for (let outer = el; outer; outer = outer.parentElement) {
      const style = getComputedStyle(outer);
      if (/auto|scroll/.test(style.overflowX) && outer !== document.documentElement && outer !== document.body) break;
      const edge = outer === document.documentElement ? innerWidth : outer.getBoundingClientRect().right;
      if ((outer === document.documentElement || /hidden|clip/.test(style.overflowX)) && right > edge + 2) {
        report(style.textOverflow === 'ellipsis' ? 'ellipsis' : 'cut', el, right - edge);
        break;
      }
    }
  }
  const pen = document.createElement('canvas').getContext('2d');
  for (const el of document.querySelectorAll('input[placeholder]')) {
    const style = getComputedStyle(el);
    pen.font = [style.fontStyle, style.fontWeight, style.fontSize, style.fontFamily].join(' ');
    const room = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const width = pen.measureText(el.placeholder).width;
    if (el.clientWidth && width > room + 1) report('tip', el, width - room);
  }
  if (t.kind === 'lesson')
    for (const el of document.querySelectorAll('article table'))
      if (wide(el.parentElement) || wide(el)) say('table', t.name + ' ' + el.parentElement.scrollWidth + '>' + el.parentElement.clientWidth);
}
say('skipped', String(skipped));
say('done', '');
`;

const found = { math: [], inline: [], cut: [], tip: [], ellipsis: [], table: [] };
let skipped = 0;

/** Opens the pages of one list in a window of its own. Resolves to whether it got to the end. */
function measure(list) {
  const outDir = mkdtempSync(path.join(os.tmpdir(), 'aimlify-phone-'));
  const env = {
    ...process.env,
    AIML_SCREENSHOT_DIR: outDir,
    AIML_VIEWPORT: `${width}x844`,
    AIML_TOUCH: '1',
    AIML_SHOTS: JSON.stringify([{ name: 'phone-layout', hash: '#/', wait: 500, js: probe(list) }]),
  };
  const child = spawn(electronBinary, ['.'], { cwd: root, env, stdio: ['ignore', 'pipe', 'inherit'] });
  let buffer = '';
  let finished = false;
  child.stdout.on('data', (chunk) => {
    buffer += chunk;
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      const m = /\[layout\] (math|inline|cut|tip|ellipsis|table|skipped|done) ?(.*)$/.exec(line);
      if (!m) continue;
      if (m[1] === 'done') finished = true;
      else if (m[1] === 'skipped') skipped += Number(m[2]);
      else found[m[1]].push(m[2]);
    }
  });
  return new Promise((resolve) =>
    child.on('exit', () => {
      rmSync(outDir, { recursive: true, force: true });
      resolve(finished);
    }),
  );
}

const lists = Array.from({ length: Math.min(jobs, chosen.length) }, (_, i) => chosen.filter((_, k) => k % jobs === i));
const ends = await Promise.all(lists.map(measure));
if (!ends.length || ends.includes(false)) {
  console.error('The layout check did not finish (is the app built? run `npm run build`).');
  process.exit(1);
}
const count = (kind) => chosen.filter((t) => t.kind === kind).length;
const locked = skipped ? ` (${skipped} locked behind a prerequisite project, skipped)` : '';
console.log(
  `Checked ${count('lesson')} lessons, ${count('sheet')} cheat sheets, ${count('problem')} problems, ${count('project')} project pages${locked}, ${count('lab')} labs and ${count('page')} other pages at ${width} × 844.`,
);
if (found.ellipsis.length) console.log(`\n${found.ellipsis.length} texts are cut short with an ellipsis (fine where the full text is one tap away):\n  ${found.ellipsis.join('\n  ')}`);
if (found.table.length) console.log(`\n${found.table.length} tables scroll sideways (fine, but keep them narrow where you can):\n  ${found.table.join('\n  ')}`);
if (found.math.length)
  console.log(`\n${found.math.length} display formulas are too wide even at the smallest size; split them with aligned or move side conditions into the text:\n  ${found.math.join('\n  ')}`);
if (found.inline.length)
  console.log(`\n${found.inline.length} formulas inside a sentence stick out of the column; shorten them, or make them display formulas:\n  ${found.inline.join('\n  ')}`);
if (found.cut.length) console.log(`\n${found.cut.length} texts run off the screen or out of their box; let them wrap:\n  ${found.cut.join('\n  ')}`);
if (found.tip.length) console.log(`\n${found.tip.length} tips are longer than their input box; shorten them, or put them under the box:\n  ${found.tip.join('\n  ')}`);
if (found.math.length || found.inline.length || found.cut.length || found.tip.length) process.exit(1);
console.log('\nEverything fits.');
