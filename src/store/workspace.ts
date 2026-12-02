import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import { durableStorage } from '@/lib/platform';

/**
 * The learner's own project work: the files they write, their README write-up and the results their
 * runs produced. Kept apart from the main progress store because it is larger and changes on every
 * keystroke; it is mirrored to native storage on phones and included in backups.
 */
export interface ProjectWork {
  /** Files the learner edits (one per step), path → text. Given files and tests always come from the app. */
  files: Record<string, string>;
  /** README write-up, section id → text. */
  writeup: Record<string, string>;
  /** Files under results/ from the latest runs: text, or "b64:" + base64 for images. */
  results: Record<string, string>;
  updatedAt: string;
}

interface WorkspaceState {
  work: Record<string, ProjectWork>;
  /** Create the project's work if needed and add starters for any files it does not have yet. */
  ensure(projectId: string, starters: Record<string, string>): void;
  setFile(projectId: string, path: string, text: string): void;
  setWriteup(projectId: string, sectionId: string, text: string): void;
  /** Merge files produced under results/ by a run. */
  addResults(projectId: string, files: Record<string, string>): void;
  resetProject(projectId: string): void;
  replaceAll(work: Record<string, ProjectWork>): void;
}

const now = () => new Date().toISOString();
const blank = (): ProjectWork => ({ files: {}, writeup: {}, results: {}, updatedAt: now() });

export const WORKSPACE_KEY = 'aimlify-projects';

export const useWorkspace = create<WorkspaceState>()(
  persist(
    (set, get) => ({
      work: {},

      ensure(projectId, starters) {
        const current = get().work[projectId];
        const missing = Object.entries(starters).filter(([path]) => !(current && path in current.files));
        if (current && !missing.length) return;
        const base = current ?? blank();
        set({ work: { ...get().work, [projectId]: { ...base, files: { ...Object.fromEntries(missing), ...base.files } } } });
      },

      setFile(projectId, path, text) {
        const w = get().work[projectId] ?? blank();
        if (w.files[path] === text) return;
        set({ work: { ...get().work, [projectId]: { ...w, files: { ...w.files, [path]: text }, updatedAt: now() } } });
      },

      setWriteup(projectId, sectionId, text) {
        const w = get().work[projectId] ?? blank();
        set({ work: { ...get().work, [projectId]: { ...w, writeup: { ...w.writeup, [sectionId]: text }, updatedAt: now() } } });
      },

      addResults(projectId, files) {
        if (!Object.keys(files).length) return;
        const w = get().work[projectId] ?? blank();
        set({ work: { ...get().work, [projectId]: { ...w, results: { ...w.results, ...files }, updatedAt: now() } } });
      },

      resetProject(projectId) {
        const rest = { ...get().work };
        delete rest[projectId];
        set({ work: rest });
      },

      replaceAll(work) {
        set({ work });
      },
    }),
    { name: WORKSPACE_KEY, version: 1, storage: createJSONStorage(() => durableStorage) },
  ),
);
