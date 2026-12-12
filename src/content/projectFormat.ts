/**
 * Portfolio projects: the content format, shared by the app and the Node scripts that check projects and
 * build reference exports. Keep this file free of app imports (no "@/" paths) so scripts can bundle it.
 *
 * A project lives in src/content/projects/NN-<id>/:
 *
 *   project.md        front matter (id, kind, paper, title, tagline, icon, gradient, hours, roles, requires, repo, added, and
 *                     optionally notebook + notebook_blurb for a Colab notebook in notebooks/ that goes further),
 *                     an introduction in Markdown, and :::writeup sections for the README
 *   steps/NN-*.md     one step each: front matter (id, title, file, kind, run, xp, minutes, timeout) and
 *                     "--- prompt", "--- starter", "--- hint" (repeatable) and "--- tests" sections
 *   given/**          files the learner starts with and does not need to change (package __init__ etc.)
 *   data/**           data files, loaded only when the project runs
 *   export/**         extra files for the exported repository; "{{placeholders}}" are filled in, and a path
 *                     segment written "dot-x" becomes ".x" (so .gitignore and .github survive bundling)
 *   reference/**      reference solutions, used only by scripts/check-projects.mjs. Never imported by the
 *                     app: projects give hints, never answers.
 */

export type ReadinessRoleId = 'ml-engineer' | 'ai-engineer' | 'infra' | 'researcher' | 'data-scientist';
export const READINESS_ROLE_IDS: ReadinessRoleId[] = ['ml-engineer', 'ai-engineer', 'infra', 'researcher', 'data-scientist'];

export interface ProjectIssue {
  file: string;
  message: string;
}

export interface ProjectStep {
  id: string;
  /** Position in the project (0-based). */
  index: number;
  title: string;
  /** "code": write a file until its tests pass. "run": also run a script that produces results/ files. */
  kind: 'code' | 'run';
  /** The workspace file this step asks the learner to write. */
  file: string;
  /** For "run" steps: the script to run (a workspace path). */
  run?: string;
  xp: number;
  minutes: number;
  /** Seconds a run of this step's script or tests may take before Python is stopped. */
  timeout: number;
  prompt: string;
  starter: string;
  hints: string[];
  tests: string;
  /** Where the tests live in the workspace and in the exported repository. */
  testFile: string;
}

export interface WriteupSection {
  id: string;
  title: string;
  prompt: string;
  /** Minimum number of words before the project can be exported. */
  minWords: number;
}

/** Portfolio projects build something to show; replications re-run a published result; research is open-ended. */
export type ProjectKind = 'portfolio' | 'replication' | 'research';
export const PROJECT_KINDS: ProjectKind[] = ['portfolio', 'replication', 'research'];

export interface ProjectMeta {
  id: string;
  kind: ProjectKind;
  /** Replications: the paper being replicated, e.g. "Zhang et al., 2017". */
  paper?: string;
  order: number;
  title: string;
  tagline: string;
  icon: string;
  gradient: string;
  hours: number;
  roles: ReadinessRoleId[];
  /** Another project that must be finished first (its files are copied in). */
  requires?: string;
  /** Default name for the exported folder and GitHub repository. */
  repo: string;
  added: string;
  /** An optional Colab notebook (notebooks/<name>.ipynb) that takes the project further, and one line about it. */
  notebook?: string;
  notebookBlurb?: string;
  intro: string;
  writeup: WriteupSection[];
}

export interface Project extends ProjectMeta {
  steps: ProjectStep[];
  /** Workspace files the learner starts with (path → text). */
  given: Record<string, string>;
}

export function parseFrontmatter(raw: string): { meta: Record<string, string>; body: string } {
  const text = raw.replace(/\r\n/g, '\n');
  if (!text.startsWith('---\n')) return { meta: {}, body: text };
  const end = text.indexOf('\n---', 3);
  if (end < 0) return { meta: {}, body: text };
  const meta: Record<string, string> = {};
  for (const line of text.slice(4, end).split('\n')) {
    const m = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
    if (m) meta[m[1]] = m[2].trim().replace(/^(["'])(.*)\1$/, '$2');
  }
  const rest = text.slice(end + 4);
  return { meta, body: rest.slice(rest.indexOf('\n') + 1) };
}

/** Split "--- name" sections (repeatable); text before the first one is a key: value header. */
export function parseSections(text: string): { header: Record<string, string>; sections: Array<{ name: string; text: string }> } {
  const header: Record<string, string> = {};
  const sections: Array<{ name: string; text: string }> = [];
  let current: { name: string; lines: string[] } | null = null;
  const close = () => {
    if (current) sections.push({ name: current.name, text: current.lines.join('\n').replace(/^\n+|\s+$/g, '') });
  };
  for (const line of text.split('\n')) {
    const s = line.match(/^---\s*([a-z][\w-]*)\s*$/i);
    if (s) {
      close();
      current = { name: s[1].toLowerCase(), lines: [] };
      continue;
    }
    if (current) current.lines.push(line);
    else {
      const m = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
      if (m) header[m[1].toLowerCase()] = m[2].trim();
    }
  }
  close();
  return { header, sections };
}

/** Pull ":::writeup" directives out of a project body; the rest is the introduction. */
function splitWriteups(body: string, file: string, issues: ProjectIssue[]): { intro: string; writeup: WriteupSection[] } {
  const writeup: WriteupSection[] = [];
  const intro = body.replace(/^:::writeup[ \t]*\n([\s\S]*?)^:::[ \t]*$/gm, (_all, inner: string) => {
    const { header, sections } = parseSections(inner);
    const prompt = sections.find((s) => s.name === 'prompt')?.text ?? '';
    if (!header.id || !header.title || !prompt) issues.push({ file, message: 'A :::writeup section needs id, title and a --- prompt' });
    writeup.push({ id: header.id ?? `section-${writeup.length + 1}`, title: header.title ?? 'Section', prompt, minWords: Number(header.words) || 30 });
    return '';
  });
  return { intro: intro.trim(), writeup };
}

export function parseProjectMeta(raw: string, dirName: string, issues: ProjectIssue[]): ProjectMeta {
  const file = `projects/${dirName}/project.md`;
  const { meta, body } = parseFrontmatter(raw);
  const { intro, writeup } = splitWriteups(body, file, issues);
  const roles = (meta.roles ?? '')
    .split(',')
    .map((r) => r.trim())
    .filter(Boolean) as ReadinessRoleId[];
  for (const r of roles) if (!READINESS_ROLE_IDS.includes(r)) issues.push({ file, message: `Unknown role "${r}"` });
  for (const key of ['id', 'title', 'tagline', 'repo']) if (!meta[key]) issues.push({ file, message: `Missing "${key}" in front matter` });
  if (!writeup.length) issues.push({ file, message: 'A project needs at least one :::writeup section' });
  if (meta.notebook && !meta.notebook_blurb) issues.push({ file, message: 'A notebook needs a notebook_blurb' });
  const kind = (meta.kind || 'portfolio') as ProjectKind;
  if (!PROJECT_KINDS.includes(kind)) issues.push({ file, message: `Unknown kind "${meta.kind}"` });
  if (kind === 'replication' && !meta.paper) issues.push({ file, message: 'A replication needs a "paper" in front matter' });
  return {
    id: meta.id ?? dirName.replace(/^\d+-/, ''),
    kind,
    paper: meta.paper || undefined,
    order: parseInt(dirName, 10) || 0,
    title: meta.title ?? dirName,
    tagline: meta.tagline ?? '',
    icon: meta.icon ?? 'FolderGit2',
    gradient: meta.gradient ?? 'from-indigo-500 to-cyan-500',
    hours: Number(meta.hours) || 6,
    roles,
    requires: meta.requires || undefined,
    repo: meta.repo ?? dirName,
    added: meta.added ?? '0.2.0',
    notebook: meta.notebook || undefined,
    notebookBlurb: meta.notebook_blurb || undefined,
    intro,
    writeup,
  };
}

export function parseStep(raw: string, fileName: string, index: number, file: string, issues: ProjectIssue[]): ProjectStep {
  const { meta, body } = parseFrontmatter(raw);
  const { sections } = parseSections(body);
  const get = (name: string) => sections.find((s) => s.name === name)?.text ?? '';
  const id = meta.id ?? fileName.replace(/^\d+-/, '').replace(/\.md$/, '');
  const kind = meta.kind === 'run' ? 'run' : 'code';
  const step: ProjectStep = {
    id,
    index,
    title: meta.title ?? id,
    kind,
    file: meta.file ?? '',
    run: meta.run || undefined,
    xp: Number(meta.xp) || 50,
    minutes: Number(meta.minutes) || 45,
    timeout: Number(meta.timeout) || (kind === 'run' ? 900 : 120),
    prompt: get('prompt'),
    starter: get('starter') ? `${get('starter')}\n` : '',
    hints: sections.filter((s) => s.name === 'hint').map((s) => s.text),
    tests: get('tests') ? `${get('tests')}\n` : '',
    testFile: `tests/test_${id.replace(/-/g, '_')}.py`,
  };
  if (!step.file) issues.push({ file, message: `Step ${id} has no "file"` });
  if (!step.prompt) issues.push({ file, message: `Step ${id} has no --- prompt` });
  if (!step.starter) issues.push({ file, message: `Step ${id} has no --- starter` });
  if (!step.tests) issues.push({ file, message: `Step ${id} has no --- tests` });
  if (step.hints.length < 2) issues.push({ file, message: `Step ${id} needs at least two hints` });
  if (kind === 'run' && !step.run) issues.push({ file, message: `Run step ${id} needs a "run" script` });
  return step;
}

/** "dot-github/workflows/x.yml" → ".github/workflows/x.yml" */
export function exportPath(rel: string): string {
  return rel
    .split('/')
    .map((seg) => (seg.startsWith('dot-') ? `.${seg.slice(4)}` : seg))
    .join('/');
}

/* ------------------------------- Workspaces -------------------------------- */

/** The files a learner starts a project with: given files plus every step's starter. */
export function starterFiles(project: Project): Record<string, string> {
  const files: Record<string, string> = { ...project.given };
  for (const s of project.steps) if (!(s.file in files)) files[s.file] = s.starter;
  return files;
}

/** Every step's tests, at their workspace paths. */
export function testFiles(project: Project): Record<string, string> {
  return Object.fromEntries(project.steps.map((s) => [s.testFile, s.tests]));
}

export function countWords(text: string): number {
  return (text.match(/[\p{L}\p{N}'’-]+/gu) ?? []).length;
}

/* --------------------------------- Exports --------------------------------- */

export interface ExportContext {
  name: string;
  year: number;
  date: string;
  writeup: Record<string, string>;
  /** Text results (e.g. results/metrics.json), for {{result:path}} placeholders. */
  results: Record<string, string>;
}

/**
 * Fill "{{placeholders}}": {{name}}, {{year}}, {{date}}, {{title}}, {{repo}}, {{writeup:<id>}},
 * {{result:<path>}} (a text result, verbatim), {{metric:<path>:<key>}} (one number or string from a
 * JSON result; the key may be a dotted path such as retrievers.hybrid.all.hit@5) and {{percent:<path>:<key>}}
 * (a 0–1 share shown as a whole percentage). Either may end in ":<digits>" for a fixed number of decimal
 * places, e.g. {{metric:results/verdict.json:slowdown:1}} → "6.1".
 */
export function fillTemplate(template: string, project: ProjectMeta, ctx: ExportContext): string {
  return template.replace(/\{\{\s*([a-z]+)(?::([^}]+?))?\s*\}\}/g, (all, key: string, arg?: string) => {
    switch (key) {
      case 'name':
        return ctx.name;
      case 'year':
        return String(ctx.year);
      case 'date':
        return ctx.date;
      case 'title':
        return project.title;
      case 'repo':
        return project.repo;
      case 'writeup':
        return (ctx.writeup[arg ?? ''] ?? '').trim() || '_(not written yet)_';
      case 'result':
        return (ctx.results[arg ?? ''] ?? '').trim();
      case 'metric':
      case 'percent': {
        // {{metric:results/metrics.json:retrievers.hybrid.all.hit@5}}: a dotted path into the JSON.
        // {{percent:…}} shows a 0–1 share as a whole percentage ("89%").
        const [path, field = '', digits] = (arg ?? '').split(':');
        const places = digits !== undefined && /^\d$/.test(digits) ? Number(digits) : undefined;
        const fixed = (x: number) => x.toLocaleString('en-US', { minimumFractionDigits: places, maximumFractionDigits: places });
        try {
          let value: unknown = JSON.parse(ctx.results[path] ?? '{}');
          for (const k of field.split('.')) value = value && typeof value === 'object' ? (value as Record<string, unknown>)[k] : undefined;
          if (typeof value === 'number' && key === 'percent') return places === undefined ? `${Math.round(value * 100)}%` : `${fixed(value * 100)}%`;
          if (typeof value === 'number' && places !== undefined) return fixed(value);
          if (typeof value === 'number') return Number.isInteger(value) ? value.toLocaleString('en-US') : String(Number(value.toPrecision(4)));
          return value === undefined || (typeof value === 'object' && value !== null) ? '?' : String(value);
        } catch {
          return '?';
        }
      }
      default:
        return all;
    }
  });
}

/** Text templates are filled in; binary results ("b64:…") are left for the caller to decode. */
const TEMPLATED = /\.(md|txt|toml|cfg|ya?ml|py|json)$|(^|\/)(LICENSE|Dockerfile|Makefile)$/;

/**
 * The files of an exported repository: the learner's workspace (minus nothing), every step's tests,
 * results, and the project's export templates filled in.
 */
export function buildExport(
  project: Project,
  workspace: Record<string, string>,
  exportTemplates: Record<string, string>,
  ctx: ExportContext,
): Record<string, string> {
  const out: Record<string, string> = { ...workspace, ...testFiles(project) };
  for (const [rel, text] of Object.entries(exportTemplates)) {
    const path = exportPath(rel);
    out[path] = TEMPLATED.test(path) ? fillTemplate(text, project, ctx) : text;
  }
  return out;
}

/** A safe folder name for an export ("My Project!" → "my-project"). */
export function safeFolderName(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '-')
      .replace(/^[-.]+|[-.]+$/g, '')
      .slice(0, 60) || 'project'
  );
}
