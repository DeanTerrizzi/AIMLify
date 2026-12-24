import { strToU8, zipSync } from 'fflate';
import { lessons, loadLessonSource } from '@/content';
import { ASK_THE_DOCS_CORPUS_VERSION, loadExportTemplates, loadProjectData, projectById } from '@/content/projects';
import { buildExport, countWords, safeFolderName, starterFiles, testFiles, type Project } from '@/content/projectFormat';
import { exportProjectToFolder, isMobileApp } from '@/lib/platform';
import { shareBinaryFile } from '@/lib/native';
import type { RunResult } from '@/lib/python';
import type { ProjectWork } from '@/store/workspace';

/** Files the learner edits in a project: one per step. */
export function editableFiles(project: Project): string[] {
  return [...new Set(project.steps.map((s) => s.file))];
}

/** Starter contents for the files the learner edits. */
export function editableStarters(project: Project): Record<string, string> {
  const all = starterFiles(project);
  return Object.fromEntries(editableFiles(project).map((f) => [f, all[f] ?? '']));
}

/**
 * Data some projects build from the app itself. "Ask the Docs" answers questions about AIMLify's own
 * lessons, so its corpus is the lesson Markdown (MIT licensed, like the rest of the app), loaded only
 * when that project needs it. It covers a fixed set of lessons: see ASK_THE_DOCS_CORPUS_VERSION.
 */
async function generatedData(project: Project): Promise<Record<string, string>> {
  if (project.id !== 'ask-the-docs') return {};
  const corpus = lessons.filter((l) => l.added === ASK_THE_DOCS_CORPUS_VERSION);
  const sources = await Promise.all(corpus.map((l) => loadLessonSource(l.id)));
  return Object.fromEntries(corpus.map((l, i) => [`data/lessons/${l.trackId}/${l.moduleId}/${l.id}.md`, sources[i]]));
}

const dataCache = new Map<string, Promise<Record<string, string>>>();

/** Data files for a project (cached after the first successful load; a failed load is retried next time). */
export function projectData(project: Project): Promise<Record<string, string>> {
  let p = dataCache.get(project.id);
  if (!p) {
    p = Promise.all([loadProjectData(project.id), generatedData(project)]).then(([files, generated]) => ({ ...files, ...generated }));
    p.catch(() => dataCache.delete(project.id));
    dataCache.set(project.id, p);
  }
  return p;
}

/**
 * Everything Python needs to run a project: data, the required project's code (Tiny GPT runs on the
 * learner's own library), given files, the learner's files, results so far and every step's tests.
 */
export async function assembleWorkspace(project: Project, all: Record<string, ProjectWork>, opts: { withTests?: boolean } = {}): Promise<Record<string, string>> {
  const files: Record<string, string> = { ...(await projectData(project)) };
  if (project.requires) {
    const dep = projectById[project.requires];
    if (dep) Object.assign(files, dep.given, editableStarters(dep), all[dep.id]?.files ?? {});
  }
  const work = all[project.id];
  Object.assign(files, project.given, editableStarters(project), work?.files ?? {}, work?.results ?? {});
  if (opts.withTests !== false) Object.assign(files, testFiles(project));
  return files;
}

/** The result of a run whose data didn't load (browser version, without a connection). */
export const DATA_NOT_LOADED: RunResult = {
  ok: false,
  phase: 'load',
  error: 'Some of this project’s files didn’t load. Check your internet connection and run it again.',
  output: '',
};

/** Steps passed, and whether the write-up is long enough, so the project can be exported. */
export function exportReadiness(project: Project, passed: Record<string, string>, work: ProjectWork | undefined) {
  const stepsLeft = project.steps.filter((s) => !passed[s.id]);
  const writeupLeft = project.writeup.filter((w) => countWords(work?.writeup[w.id] ?? '') < w.minWords);
  return { ready: !stepsLeft.length && !writeupLeft.length, stepsLeft, writeupLeft };
}

function toBytes(value: string): Uint8Array {
  if (!value.startsWith('b64:')) return strToU8(value);
  const bin = atob(value.slice(4));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function toBase64(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** The repository files for a finished project. */
export async function buildProjectExport(project: Project, all: Record<string, ProjectWork>, name: string): Promise<Record<string, string>> {
  const work = all[project.id];
  const workspace = await assembleWorkspace(project, all, { withTests: false });
  const templates = await loadExportTemplates(project.id);
  const results = Object.fromEntries(Object.entries(work?.results ?? {}).filter(([, v]) => !v.startsWith('b64:')));
  const now = new Date();
  return buildExport(project, workspace, templates, {
    name: name.trim() || 'An AIMLify learner',
    year: now.getFullYear(),
    date: now.toISOString().slice(0, 10),
    writeup: work?.writeup ?? {},
    results,
  });
}

export type ExportOutcome = { kind: 'folder'; path: string } | { kind: 'zip' } | { kind: 'shared' } | { kind: 'canceled' } | { kind: 'error'; message: string };

/**
 * Export a project: a new folder on desktop, a zip download in a browser, or a zip through the
 * share sheet on phones. Everything sits inside one top-level folder named after the repository.
 */
export async function exportProject(project: Project, all: Record<string, ProjectWork>, name: string, folderName = project.repo): Promise<ExportOutcome> {
  const files = await buildProjectExport(project, all, name).catch(() => null);
  if (!files) return { kind: 'error', message: DATA_NOT_LOADED.error ?? '' };
  const folder = safeFolderName(folderName);
  const desktop = exportProjectToFolder(folder, files);
  if (desktop) {
    const r = await desktop;
    if (r.ok && r.path) return { kind: 'folder', path: r.path };
    return r.canceled ? { kind: 'canceled' } : { kind: 'error', message: r.error ?? 'The export failed.' };
  }
  const zip = zipSync(Object.fromEntries(Object.entries(files).map(([path, value]) => [`${folder}/${path}`, toBytes(value)])), { level: 6 });
  if (isMobileApp) {
    const ok = await shareBinaryFile(`${folder}.zip`, toBase64(zip), `${project.title}: your project`);
    return ok ? { kind: 'shared' } : { kind: 'error', message: 'The zip could not be shared.' };
  }
  const url = URL.createObjectURL(new Blob([zip as BlobPart], { type: 'application/zip' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = `${folder}.zip`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  return { kind: 'zip' };
}
