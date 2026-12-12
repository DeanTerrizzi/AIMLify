/**
 * Loads the portfolio projects (see projectFormat.ts for the format). Steps and given files are bundled;
 * data files and export templates load on demand; reference solutions are never imported.
 */
import { parseProjectMeta, parseStep, type Project, type ProjectIssue } from './projectFormat';

const metaSources = import.meta.glob('./projects/*/project.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const stepSources = import.meta.glob('./projects/*/steps/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const givenSources = import.meta.glob('./projects/*/given/**/*', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const dataLoaders = import.meta.glob('./projects/*/data/**/*', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
const exportLoaders = import.meta.glob('./projects/*/export/**/*', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;

export const projectIssues: ProjectIssue[] = [];

/** "./projects/01-minigrad/steps/01-x.md" → ["01-minigrad", "steps/01-x.md"] */
function split(path: string): [string, string] {
  const rest = path.replace(/^\.\/projects\//, '');
  const i = rest.indexOf('/');
  return [rest.slice(0, i), rest.slice(i + 1)];
}

function byDir<T>(sources: Record<string, T>, prefix: string): Map<string, Array<[string, T]>> {
  const out = new Map<string, Array<[string, T]>>();
  for (const [path, value] of Object.entries(sources).sort(([a], [b]) => a.localeCompare(b))) {
    const [dir, rel] = split(path);
    if (!rel.startsWith(prefix)) continue;
    const list = out.get(dir) ?? [];
    list.push([rel.slice(prefix.length), value]);
    out.set(dir, list);
  }
  return out;
}

const stepsByDir = byDir(stepSources, 'steps/');
const givenByDir = byDir(givenSources, 'given/');

const loaded = Object.entries(metaSources)
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([path, raw]) => {
    const [dir] = split(path);
    const meta = parseProjectMeta(raw, dir, projectIssues);
    const steps = (stepsByDir.get(dir) ?? []).map(([name, text], index) => parseStep(text, name, index, `projects/${dir}/steps/${name}`, projectIssues));
    const given = Object.fromEntries(givenByDir.get(dir) ?? []);
    return { dir, project: { ...meta, steps, given } satisfies Project };
  });

export const projects: Project[] = loaded.map((l) => l.project);
export const projectById: Record<string, Project> = Object.fromEntries(projects.map((p) => [p.id, p]));
const dirById: Record<string, string> = Object.fromEntries(loaded.map((l) => [l.project.id, l.dir]));

async function loadGroup(loaders: Record<string, () => Promise<string>>, projectId: string, prefix: string): Promise<Record<string, string>> {
  const dir = dirById[projectId];
  const entries = Object.entries(loaders).filter(([path]) => path.startsWith(`./projects/${dir}/${prefix}`));
  const files = await Promise.all(entries.map(async ([path, load]) => [path.slice(`./projects/${dir}/${prefix}`.length), await load()] as const));
  return Object.fromEntries(files);
}

/** Data files for a project, at their workspace paths (e.g. "data/shakespeare.txt"). */
export async function loadProjectData(projectId: string): Promise<Record<string, string>> {
  const files = await loadGroup(dataLoaders, projectId, 'data/');
  return Object.fromEntries(Object.entries(files).map(([rel, text]) => [`data/${rel}`, text]));
}

/** Export templates (paths still use the "dot-" convention; see exportPath). */
export function loadExportTemplates(projectId: string): Promise<Record<string, string>> {
  return loadGroup(exportLoaders, projectId, 'export/');
}

export const projectStepCount = projects.reduce((n, p) => n + p.steps.length, 0);

/**
 * The lessons "Ask the Docs" searches: the 116 that AIMLify launched with (lessons without a later `added`
 * version). Its labelled questions were written for exactly these lessons, so the corpus stays fixed as the
 * app grows; a newer lesson that also answers a question would turn a correct retrieval into a "miss".
 * src/lib/projects.ts builds the corpus with it; scripts/check-projects.mjs and the project's Colab notebook
 * apply the same rule.
 */
export const ASK_THE_DOCS_CORPUS_VERSION = '0.1.0';
