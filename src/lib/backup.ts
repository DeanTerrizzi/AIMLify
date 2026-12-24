/** Moving progress between devices: export, import (combined or replaced), and undoing an import. */
import { projectById } from '@/content/projects';
import { initialData } from '@/store/initial';
import { useProgress, type ProgressData } from '@/store/progress';
import { useWorkspace } from '@/store/workspace';
import { readBackup, writeBackup, type Backup } from './backupFormat';
import { combineDrafts, combineProgress, combineWork } from './combine';
import { allDrafts, replaceDrafts } from './drafts';
import { durableStorage } from './platform';
import { editableStarters } from './projects';

export type ImportMode = 'combine' | 'replace';
type Contents = Omit<Backup, 'exportedAt'>;

/** This device's progress without the store's actions. */
function progressHere(): ProgressData {
  const s = useProgress.getState();
  return Object.fromEntries((Object.keys(initialData()) as (keyof ProgressData)[]).map((k) => [k, s[k]])) as unknown as ProgressData;
}

const contentsHere = (): Contents => ({ progress: progressHere(), work: useWorkspace.getState().work, drafts: allDrafts() });

export function exportBackup(): string {
  const { progress, work, drafts } = contentsHere();
  return writeBackup(progress, work, drafts);
}

/** What this device would hold after combining it with a backup. */
export function combined(backup: Contents): Contents {
  const here = contentsHere();
  const starters = new Map<string, Record<string, string>>();
  const passed = (from: ProgressData, projectId: string, path: string) =>
    projectById[projectId]?.steps.filter((s) => s.file === path && from.projects[projectId]?.steps[s.id]).length ?? 0;
  return {
    progress: combineProgress(here.progress, backup.progress),
    work: combineWork(here.work, backup.work, {
      starter(projectId, path) {
        const project = projectById[projectId];
        if (project && !starters.has(projectId)) starters.set(projectId, editableStarters(project));
        return starters.get(projectId)?.[path];
      },
      passed: (projectId, path) => ({ here: passed(here.progress, projectId, path), other: passed(backup.progress, projectId, path) }),
    }),
    drafts: combineDrafts(here.drafts, backup.drafts, { here: here.progress.exercises, other: backup.progress.exercises }),
  };
}

/** True if combining with the backup would change nothing here. */
export function nothingNew(backup: Contents): boolean {
  return same(contentsHere(), combined(backup));
}

function same(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false;
  const [x, y] = [a as Record<string, unknown>, b as Record<string, unknown>];
  const keys = new Set([...Object.keys(x), ...Object.keys(y)]);
  return [...keys].every((k) => same(x[k], y[k]));
}

/** The numbers shown before an import. */
export function tally({ progress }: Contents) {
  return {
    xp: progress.xp,
    lessons: Object.keys(progress.lessons).length,
    problems: Object.values(progress.problems).filter((p) => p.status === 'solved').length,
    exercises: Object.keys(progress.exercises).length,
    projectSteps: Object.values(progress.projects).reduce((n, p) => n + Object.keys(p.steps).length, 0),
    cards: Object.keys(progress.cards).length,
    bestStreak: progress.streak.best,
  };
}
export const tallyHere = () => tally(contentsHere());

function put({ progress, work, drafts }: Contents) {
  // Drafts first: they're read when an exercise opens, and the stores redraw the page.
  replaceDrafts(drafts);
  useWorkspace.getState().replaceAll(work);
  useProgress.setState(progress);
}

/* ------------------------------ Undo ------------------------------ */

const UNDO_KEY = 'aimlify-before-import';
const UNDO_DAYS = 30;
interface Undo extends Contents {
  at: string;
}
/** Kept in memory when there's no room to store it. */
let undoInMemory: Undo | null = null;

function saveUndo() {
  const undo: Undo = { at: new Date().toISOString(), ...contentsHere() };
  const json = JSON.stringify(undo);
  durableStorage.setItem(UNDO_KEY, json);
  const stored = durableStorage.getItem(UNDO_KEY) === json;
  if (!stored) durableStorage.removeItem(UNDO_KEY);
  undoInMemory = stored ? null : undo;
}

function readUndo(): Undo | null {
  if (undoInMemory) return undoInMemory;
  try {
    const undo = JSON.parse(durableStorage.getItem(UNDO_KEY) ?? 'null') as Undo | null;
    if (!undo) return null;
    if (Date.now() - new Date(undo.at).getTime() < UNDO_DAYS * 86400000) return undo;
  } catch {
    /* damaged: drop it */
  }
  forgetUndo();
  return null;
}

function forgetUndo() {
  undoInMemory = null;
  durableStorage.removeItem(UNDO_KEY);
}

/** When the last import happened, if it can still be undone. */
export const undoableImport = (): string | null => readUndo()?.at ?? null;

/** Puts back everything as it was before the last import. */
export function undoImport(): boolean {
  const undo = readUndo();
  if (!undo) return false;
  put(undo);
  forgetUndo();
  return true;
}

/* ------------------------------ Import and reset ------------------------------ */

/**
 * Brings in a backup. Combining keeps this device's name and settings. Replacing takes the file's, except for
 * what belongs to the device itself: its name in the XP ledger, its reminders and the version it last ran.
 * Returns how many achievements the import completed.
 */
export function importBackup(backup: Contents, mode: ImportMode): number {
  const here = progressHere();
  // Nothing to go back to on a new installation.
  if (here.profile.onboarded) saveUndo();
  if (mode === 'combine') put(combined(backup));
  else {
    const { reminders, reminderTime, reminderAsked } = here.settings;
    put({
      ...backup,
      progress: {
        ...backup.progress,
        profile: { ...backup.progress.profile, onboarded: true },
        device: here.device,
        lastSeenVersion: here.lastSeenVersion ?? backup.progress.lastSeenVersion,
        settings: { ...backup.progress.settings, reminders, reminderTime, reminderAsked },
      },
    });
  }
  return useProgress.getState().settleAchievements();
}

/** Deletes everything the learner has done, including the copy kept for undoing an import. */
export function resetEverything(): void {
  forgetUndo();
  put({ progress: initialData(), work: {}, drafts: {} });
}

export { readBackup };
