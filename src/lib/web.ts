/**
 * The browser version (`npm run build:web`): saves AIMLify's files in the browser for offline use, moves to new
 * releases, keeps several open tabs in step and offers to install. The desktop and phone apps don't use any of it.
 *
 * The files themselves are looked after by a service worker, web/sw.js; this is the page's side of the conversation.
 */
import { useSyncExternalStore } from 'react';
import type { UpdateStatus } from './platform';

/** True in the site built for browsers; false in the apps and while developing. */
export const isWebVersion = import.meta.env.MODE === 'web';

type Answer<T> = { value: T; error?: undefined } | { error: string };

/** Send a request to a service worker and wait for its answer. */
function ask<T = void>(worker: ServiceWorker | null | undefined, type: string, data: Record<string, unknown> = {}): Promise<T> {
  return new Promise((resolve, reject) => {
    if (!worker) {
      reject(new Error('This browser isn’t letting AIMLify save files, perhaps because it’s a private window.'));
      return;
    }
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = (e: MessageEvent<Answer<T>>) => {
      port1.close();
      if (e.data.error !== undefined) reject(new Error(e.data.error));
      else resolve(e.data.value);
    };
    worker.postMessage({ ...data, type }, [port2]);
  });
}

/* --------------------------------- Updates --------------------------------- */

let registration: ServiceWorkerRegistration | undefined;
let update: UpdateStatus | undefined;
const updateListeners = new Set<(s: UpdateStatus) => void>();

/** Resolves once a new release has been downloaded, or to false if the download failed. */
function downloaded(worker: ServiceWorker): Promise<boolean> {
  return new Promise((resolve) => {
    const check = () => {
      if (worker.state === 'installing') return;
      worker.removeEventListener('statechange', check);
      resolve(worker.state !== 'redundant');
    };
    worker.addEventListener('statechange', check);
    check();
  });
}

/** Tell the app that a new release is ready to take over. */
async function announce(worker: ServiceWorker): Promise<UpdateStatus> {
  update = { state: 'downloaded', version: await ask<string>(worker, 'version') };
  for (const listener of updateListeners) listener(update);
  return update;
}

export function onWebUpdate(listener: (s: UpdateStatus) => void): () => void {
  updateListeners.add(listener);
  if (update) listener(update);
  return () => void updateListeners.delete(listener);
}

/** Look for a new release on the site and download it. */
export async function checkWebUpdate(version: string, manual: boolean): Promise<UpdateStatus> {
  if (!registration) return { state: 'none', version, manual };
  try {
    await registration.update();
  } catch {
    return { state: 'error', message: 'Could not reach the AIMLify site. Check your internet connection.', manual };
  }
  const worker = registration.installing ?? registration.waiting;
  // Without a release in charge there's nothing to replace: this is still the first visit.
  if (!worker || !navigator.serviceWorker.controller) return { state: 'none', version, manual };
  if (!(await downloaded(worker))) return { state: 'error', message: 'The new version didn’t download completely. Try again later.', manual };
  return announce(worker);
}

/** Switch to the downloaded release. The page reloads when it takes over (see startWeb). */
export function installWebUpdate(): void {
  const waiting = registration?.waiting;
  if (waiting) void ask(waiting, 'activate').catch(() => location.reload());
  else location.reload();
}

/* -------------------------- When something doesn't load ------------------------- */

const RECOVERED_AT = 'aimlify-recovered-at';

/** Errors from `import()` and from stylesheets that belong to it, in the words of each browser. */
export function isLoadFailure(error: unknown): boolean {
  return /dynamically imported module|Importing a module script failed|Unable to preload CSS|Load failed|Failed to fetch/i.test(String((error as Error | null)?.message ?? error));
}

/**
 * Part of the app didn't load. With a connection, that's because a new release has replaced the files this page is
 * looking for (or because of a passing network problem), and moving to that release or reloading solves it: the page
 * then reloads by itself. Returns 'offline' or 'failed' when it can't help.
 */
export async function recover(): Promise<'reloading' | 'offline' | 'failed'> {
  try {
    await fetch(new URL('sw.js', document.baseURI), { cache: 'no-store' });
  } catch {
    return 'offline';
  }
  try {
    // Once a minute at most, so a file that's really missing can't cause endless reloading.
    if (Date.now() - Number(sessionStorage.getItem(RECOVERED_AT) ?? 0) < 60_000) return 'failed';
    sessionStorage.setItem(RECOVERED_AT, String(Date.now()));
    await registration?.update();
    const worker = registration?.installing ?? registration?.waiting;
    if (worker) await downloaded(worker);
  } catch {
    return 'failed';
  }
  installWebUpdate();
  return 'reloading';
}

/* ------------------------------- Offline copy ------------------------------- */

interface SavedFiles {
  keepAll: boolean;
  files: { url: string; bytes: number; saved: boolean }[];
}

export interface OfflineCopy {
  /** The learner asked for everything to be kept, so updates bring all of their files too. */
  keepAll: boolean;
  done: number;
  total: number;
}

const savedFiles = () => ask<SavedFiles>(navigator.serviceWorker?.controller, 'status');

function copyOf({ keepAll, files }: SavedFiles): OfflineCopy {
  const sum = (list: SavedFiles['files']) => list.reduce((n, f) => n + f.bytes, 0);
  return { keepAll, done: sum(files.filter((f) => f.saved)), total: sum(files) };
}

/** How much of AIMLify is saved in this browser, or null if the browser can't save it. */
export async function offlineCopy(): Promise<OfflineCopy | null> {
  try {
    return copyOf(await savedFiles());
  } catch {
    return null;
  }
}

/** Save every lesson, lab and project, and Python, in this browser. */
export async function saveEverything(onProgress: (done: number, total: number) => void, signal: AbortSignal): Promise<void> {
  const worker = navigator.serviceWorker?.controller;
  void navigator.storage?.persist?.();
  await ask(worker, 'keepAll', { on: true });
  try {
    const before = await savedFiles();
    let { done } = copyOf(before);
    const { total } = copyOf(before);
    onProgress(done, total);
    const queue = before.files.filter((f) => !f.saved);
    const next = async () => {
      for (let f = queue.shift(); f; f = queue.shift()) {
        // The service worker sees this request, answers it and saves the file.
        const res = await fetch(f.url, { signal });
        await res.arrayBuffer();
        done += f.bytes;
        onProgress(done, total);
      }
    };
    await Promise.all(Array.from({ length: 6 }, next));
    // The last files may still be on their way into storage.
    for (let i = 0; i < 20; i++) {
      if ((await savedFiles()).files.every((f) => f.saved)) return;
      await new Promise((r) => setTimeout(r, 250));
    }
    throw new Error('There isn’t enough free space in this browser.');
  } catch (error) {
    await ask(worker, 'keepAll', { on: false });
    throw error;
  }
}

/** Remove the lessons, labs and Python files again. The app still opens, and saves what you use. */
export const removeOfflineCopy = () => ask(navigator.serviceWorker?.controller, 'forget');

/* --------------------------------- Installing -------------------------------- */

interface InstallPrompt extends Event {
  prompt(): Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

let installPrompt: InstallPrompt | null = null;
const installListeners = new Set<() => void>();
function setInstallPrompt(prompt: InstallPrompt | null) {
  installPrompt = prompt;
  installListeners.forEach((l) => l());
}

/** True when AIMLify was opened from the Home Screen, the Dock or the app list rather than in a tab. */
export const isInstalled = () => window.matchMedia?.('(display-mode: standalone)').matches || (navigator as { standalone?: boolean }).standalone === true;

/** A function that shows the browser's own install dialog, or null where there isn't one (Safari and Firefox). */
export function useInstall(): (() => void) | null {
  const prompt = useSyncExternalStore(
    (listener) => {
      installListeners.add(listener);
      return () => void installListeners.delete(listener);
    },
    () => installPrompt,
  );
  return prompt && (() => void prompt.prompt().then(({ outcome }) => outcome === 'accepted' && setInstallPrompt(null)));
}

/* ---------------------------------- Start-up --------------------------------- */

/** Call first thing. `reloadStore` re-reads one of the saved stores after another tab has changed it. */
export function listenToBrowser(reloadStore: (key: string) => void): void {
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    setInstallPrompt(e as InstallPrompt);
  });
  window.addEventListener('storage', (e) => e.key && reloadStore(e.key));
}

/** Call once the app is on screen: saving files for offline use shouldn't slow down the first visit. */
export async function startServiceWorker(): Promise<void> {
  const container = navigator.serviceWorker as ServiceWorkerContainer | undefined;
  if (!container) return;

  let inCharge = Boolean(container.controller);
  container.addEventListener('controllerchange', () => {
    // A new release took over from the one this page came from, so move to it.
    if (inCharge) location.reload();
    inCharge = true;
    // First visit: the page loaded its files before the worker was there to save them.
    const urls = [location.origin + location.pathname, ...performance.getEntriesByType('resource').map((r) => r.name)];
    void ask(container.controller, 'loaded', { urls }).catch(() => undefined);
  });

  try {
    registration = await container.register(new URL('sw.js', document.baseURI));
  } catch {
    return; // private windows and strict settings: AIMLify still works, but only online
  }
  if (registration.waiting && container.controller) void announce(registration.waiting);
  registration.addEventListener('updatefound', () => {
    const worker = registration?.installing;
    if (worker && container.controller) void downloaded(worker).then((ok) => (ok ? announce(worker) : undefined));
  });
  // Browsers look for updates when a page opens; a tab that stays open for days needs a nudge.
  let checked = Date.now();
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible' || Date.now() - checked < 6 * 3600_000) return;
    checked = Date.now();
    void registration?.update().catch(() => undefined);
  });
}

/**
 * Ask the browser not to clear saved progress when it runs low on space. Chrome, Edge and Safari decide by themselves;
 * Firefox asks the learner, so there it's left to the "save everything" button.
 */
export async function protectProgress(): Promise<void> {
  if (/Firefox\//.test(navigator.userAgent) || !navigator.storage?.persist) return;
  if (!(await navigator.storage.persisted())) await navigator.storage.persist();
}
