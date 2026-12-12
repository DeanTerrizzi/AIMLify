import fs from 'node:fs';
import path from 'node:path';
import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { lessons } from '../src/content';
import { ASK_THE_DOCS_CORPUS_VERSION, projectById, projectIssues, projects } from '../src/content/projects';
import { buildExport, countWords, exportPath, fillTemplate, safeFolderName, starterFiles, testFiles, type Project } from '../src/content/projectFormat';
import { KATEX_MACROS_PLAIN } from './katex-macros';

const root = path.resolve(__dirname, '../src/content/projects');
const dirs = fs.readdirSync(root).filter((d) => fs.existsSync(path.join(root, d, 'project.md')));

describe('portfolio projects', () => {
  it('parse without issues', () => {
    expect(projectIssues).toEqual([]);
    expect(projects.length).toBe(dirs.length);
  });

  it('have unique ids, the right number of steps, hints, tests and write-up sections', () => {
    expect(new Set(projects.map((p) => p.id)).size).toBe(projects.length);
    // Portfolio projects build something sizeable; a replication is a focused afternoon.
    const range = { portfolio: [6, 8], replication: [3, 6], research: [5, 8] } as const;
    for (const p of projects) {
      expect(p.steps.length, p.id).toBeGreaterThanOrEqual(range[p.kind][0]);
      expect(p.steps.length, p.id).toBeLessThanOrEqual(range[p.kind][1]);
      if (p.kind === 'replication') expect(p.paper, p.id).toBeTruthy();
      expect(new Set(p.steps.map((s) => s.id)).size, p.id).toBe(p.steps.length);
      expect(new Set(p.steps.map((s) => s.testFile)).size, p.id).toBe(p.steps.length);
      expect(p.writeup.length, p.id).toBeGreaterThanOrEqual(3);
      expect(p.roles.length, p.id).toBeGreaterThan(0);
      for (const s of p.steps) {
        expect(s.hints.length, `${p.id}/${s.id}`).toBeGreaterThanOrEqual(2);
        expect(s.tests, `${p.id}/${s.id}`).toMatch(/^def test_/m);
        expect(s.starter, `${p.id}/${s.id}`).toMatch(/TODO/);
        if (s.kind === 'run') expect(s.run, `${p.id}/${s.id}`).toBeTruthy();
      }
    }
  });

  it('only require projects that exist, without cycles', () => {
    for (const p of projects) {
      const seen = new Set<string>();
      let cur: Project | undefined = p;
      while (cur?.requires) {
        expect(projectById[cur.requires], `${p.id} requires ${cur.requires}`).toBeTruthy();
        expect(seen.has(cur.requires), `cycle at ${cur.requires}`).toBe(false);
        seen.add(cur.requires);
        cur = projectById[cur.requires];
      }
    }
  });

  it('have a complete reference solution and export templates', () => {
    for (const dir of dirs) {
      const p = projects.find((x) => fs.readFileSync(path.join(root, dir, 'project.md'), 'utf8').includes(`id: ${x.id}`))!;
      for (const s of p.steps) expect(fs.existsSync(path.join(root, dir, 'reference', s.file)), `${dir}: reference for ${s.file}`).toBe(true);
      for (const f of ['README.md', 'LICENSE', 'requirements.txt', 'pyproject.toml', 'dot-gitignore', 'dot-github/workflows/tests.yml']) {
        expect(fs.existsSync(path.join(root, dir, 'export', f)), `${dir}: export/${f}`).toBe(true);
      }
      const readme = fs.readFileSync(path.join(root, dir, 'export', 'README.md'), 'utf8');
      for (const w of p.writeup) expect(readme, `${dir}: README uses {{writeup:${w.id}}}`).toContain(`{{writeup:${w.id}}}`);
    }
  });

  it('link only to notebooks that exist, with no saved outputs', () => {
    for (const p of projects.filter((x) => x.notebook)) {
      const file = path.resolve(__dirname, '../notebooks', `${p.notebook}.ipynb`);
      expect(fs.existsSync(file), file).toBe(true);
      const nb = JSON.parse(fs.readFileSync(file, 'utf8')) as { cells: { cell_type: string; outputs?: unknown[] }[] };
      expect(nb.cells.every((c) => c.cell_type !== 'code' || !c.outputs?.length), file).toBe(true);
    }
  });

  it('never import reference solutions into the app', () => {
    const loaders = ['src/content/projects.ts', 'src/lib/projects.ts'].map((f) => fs.readFileSync(path.resolve(__dirname, '..', f), 'utf8'));
    for (const src of loaders) expect(src).not.toMatch(/reference\//);
  });

  it('label Ask the Docs questions only with lessons in its fixed corpus', () => {
    const corpus = new Set(lessons.filter((l) => l.added === ASK_THE_DOCS_CORPUS_VERSION).map((l) => l.id));
    expect(corpus.size).toBe(116);
    const file = path.join(root, '03-ask-the-docs/data/questions.jsonl');
    const questions = fs.readFileSync(file, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l) as { id: string; lessons: string[]; answerable: boolean });
    expect(questions.filter((q) => q.answerable).length).toBe(145);
    for (const q of questions.filter((x) => x.answerable)) {
      expect(q.lessons.length, q.id).toBeGreaterThan(0);
      for (const id of q.lessons) expect(corpus.has(id), `${q.id} names ${id}, which isn't in the corpus`).toBe(true);
    }
  });

  it('have Markdown math that compiles', () => {
    for (const p of projects) {
      const texts = [p.intro, ...p.writeup.map((w) => w.prompt), ...p.steps.flatMap((s) => [s.prompt, ...s.hints])];
      for (const t of texts) {
        for (const m of t.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '').matchAll(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g)) {
          expect(() => katex.renderToString(m[1] ?? m[2], { throwOnError: true, macros: { ...KATEX_MACROS_PLAIN } }), `${p.id}: ${m[0]}`).not.toThrow();
        }
      }
    }
  });
});

describe('project format helpers', () => {
  const sample = projects[0];

  it('maps dot- path segments', () => {
    expect(exportPath('dot-github/workflows/tests.yml')).toBe('.github/workflows/tests.yml');
    expect(exportPath('dot-gitignore')).toBe('.gitignore');
    expect(exportPath('src/dotted-name.py')).toBe('src/dotted-name.py');
  });

  it('makes safe folder names', () => {
    expect(safeFolderName('My Project!')).toBe('my-project');
    expect(safeFolderName('../../etc')).toBe('etc');
    expect(safeFolderName('   ')).toBe('project');
  });

  it('counts words', () => {
    expect(countWords('Hello, world! It’s a **bold** move.')).toBe(6);
    expect(countWords('')).toBe(0);
  });

  it('fills templates', () => {
    const ctx = { name: 'Ada', year: 2026, date: '2026-12-02', writeup: { overview: 'I built it.' }, results: { 'results/m.json': '{"acc": 0.98123, "n": 9610, "pct": 98.1}' } };
    const out = fillTemplate('{{name}} {{year}} {{writeup:overview}} {{writeup:missing}} {{metric:results/m.json:acc}} {{metric:results/m.json:n}} {{metric:results/m.json:pct}} {{metric:results/m.json:nope}} {{unknown}}', sample, ctx);
    expect(out).toBe('Ada 2026 I built it. _(not written yet)_ 0.9812 9,610 98.1 ? {{unknown}}');
    const nested = { ...ctx, results: { 'm.json': '{"r": {"hybrid": {"all": {"hit@5": 0.8897}}}, "n": 3}' } };
    expect(fillTemplate('{{metric:m.json:r.hybrid.all.hit@5}} {{metric:m.json:r.hybrid}} {{metric:m.json:n.x}}', sample, nested)).toBe('0.8897 ? ?');
    expect(fillTemplate('{{percent:m.json:r.hybrid.all.hit@5}} {{percent:m.json:r}}', sample, nested)).toBe('89% ?');
    expect(fillTemplate('{{metric:m.json:r.hybrid.all.hit@5:1}} {{metric:m.json:n:2}} {{percent:m.json:r.hybrid.all.hit@5:1}} {{metric:m.json:n:x}}', sample, nested)).toBe('0.9 3.00 89.0% 3');
  });

  it('builds an export with tests, templates and the learner’s files', () => {
    const files = buildExport(sample, { ...starterFiles(sample), 'results/x.json': '{}' }, { 'dot-gitignore': '*.pyc\n', 'README.md': '# {{title}} by {{name}}' }, { name: 'Ada', year: 2026, date: '2026-12-02', writeup: {}, results: {} });
    expect(files['.gitignore']).toBe('*.pyc\n');
    expect(files['README.md']).toBe(`# ${sample.title} by Ada`);
    for (const t of Object.keys(testFiles(sample))) expect(files[t]).toBeTruthy();
    expect(files['results/x.json']).toBe('{}');
  });
});
