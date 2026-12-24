/**
 * Python packages kept on the device. Python itself and NumPy ship inside the app (python-plugin.mts); the others,
 * such as pandas and scikit-learn, are downloaded the first time code imports them and then kept in IndexedDB, so
 * they work offline from then on. Settings can download them all at once.
 *
 * Used by the Python worker and by the Settings page, so nothing here may touch the DOM.
 */
import list from './python-packages.json';

export interface PackageFile {
  name: string;
  /** Module names, for packages that content imports directly (the rest are only dependencies). */
  imports?: string[];
  file: string;
  bytes: number;
  sha256: string;
}

export const PYODIDE_VERSION: string = list.pyodide;
/** Where packages that don't ship with the app come from. */
export const PACKAGE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
/** Shipped inside the app. */
export const BUNDLED_PACKAGES: PackageFile[] = list.bundled;
/** Everything else that the lessons, problems and projects use. */
export const EXTRA_PACKAGES: PackageFile[] = list.extra;

const STORE = 'packages';
/** File names repeat between Pyodide releases that aren't compatible, so the version is part of the key. */
const keyOf = (file: string) => `${PYODIDE_VERSION}/${file}`;

function openStore(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open('aimlify-python', 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error('The package store is busy'));
  });
}

async function withStore<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await openStore();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = work(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

/** A saved package, or null if it isn't on this device (or storage is unavailable, as in some private windows). */
export async function readPackage(file: string): Promise<ArrayBuffer | null> {
  try {
    const data = await withStore<unknown>('readonly', (s) => s.get(keyOf(file)));
    return data instanceof ArrayBuffer ? data : null;
  } catch {
    return null;
  }
}

/** Keep a package for offline use. Returns false when the device has no room or no storage. */
export async function savePackage(file: string, data: ArrayBuffer): Promise<boolean> {
  try {
    await withStore('readwrite', (s) => s.put(data, keyOf(file)));
    return true;
  } catch {
    return false;
  }
}

/** File names of the packages on this device, for the current Python version. */
export async function savedPackages(): Promise<Set<string>> {
  try {
    const keys = await withStore('readonly', (s) => s.getAllKeys());
    return new Set(keys.map(String).filter((k) => k.startsWith(`${PYODIDE_VERSION}/`)).map((k) => k.slice(PYODIDE_VERSION.length + 1)));
  } catch {
    return new Set();
  }
}

export async function clearPackages(): Promise<void> {
  try {
    await withStore('readwrite', (s) => s.clear());
  } catch {
    /* nothing to clear */
  }
}

/** Remove packages left behind by an older Python version. */
export async function prunePackages(): Promise<void> {
  try {
    const keys = await withStore('readonly', (s) => s.getAllKeys());
    for (const key of keys.map(String)) if (!key.startsWith(`${PYODIDE_VERSION}/`)) await withStore('readwrite', (s) => s.delete(key));
  } catch {
    /* best effort */
  }
}

/**
 * Browser version: whether Python itself has been saved in this browser (web/sw.js does that when it's first used).
 * `base` is the address of the python/ folder. The apps contain it, so they never ask.
 */
export async function runtimeSaved(base: string): Promise<boolean> {
  try {
    const cache = await caches.open('aimlify-files');
    return Boolean(await cache.match(`${base}pyodide.asm.wasm`, { ignoreSearch: true }));
  } catch {
    return false;
  }
}

/** A SHA-256 hash in the form that `fetch` checks downloads against. */
export function integrityOf(sha256: string): string {
  const bytes = sha256.match(/../g) ?? [];
  return `sha256-${btoa(String.fromCharCode(...bytes.map((h) => parseInt(h, 16))))}`;
}

/** Download every package that isn't here yet. `onProgress` gets the bytes finished so far out of the total. */
export async function downloadPackages(onProgress: (done: number, total: number) => void, signal?: AbortSignal): Promise<void> {
  const saved = await savedPackages();
  const total = EXTRA_PACKAGES.reduce((n, p) => n + p.bytes, 0);
  let done = EXTRA_PACKAGES.filter((p) => saved.has(p.file)).reduce((n, p) => n + p.bytes, 0);
  onProgress(done, total);
  const queue = EXTRA_PACKAGES.filter((p) => !saved.has(p.file));
  const worker = async () => {
    for (let p = queue.shift(); p; p = queue.shift()) {
      signal?.throwIfAborted();
      const res = await fetch(PACKAGE_URL + p.file, { integrity: integrityOf(p.sha256), signal });
      if (!res.ok) throw new Error(`${p.name}: HTTP ${res.status}`);
      if (!(await savePackage(p.file, await res.arrayBuffer()))) throw new Error('There isn’t enough free space on this device.');
      done += p.bytes;
      onProgress(done, total);
    }
  };
  await Promise.all([worker(), worker(), worker()]);
}
