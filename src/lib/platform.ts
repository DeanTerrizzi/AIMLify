/** Typed access to the Electron preload bridge, with browser fallbacks for `vite dev` in a normal browser. */
import { isNativeApp, mirrorToNative, nativePlatform } from './native';
import { checkWebUpdate, installWebUpdate, isWebVersion, onWebUpdate } from './web';

export interface AppInfo {
  version: string;
  platform: string;
  arch: string;
  electron?: string;
  chrome?: string;
  isPackaged: boolean;
  isScreenshot: boolean;
  /** Screenshot runs normally seed a demo profile; this skips it to show onboarding. */
  freshProfile?: boolean;
  repoUrl: string;
  dataPath?: string;
}

export type UpdateStatus =
  | { state: 'idle' }
  | { state: 'dev' }
  | { state: 'checking'; manual: boolean }
  | { state: 'none'; version: string; manual: boolean }
  | { state: 'available'; version: string; url: string; notes?: string; manual: boolean; canAutoInstall: boolean }
  | { state: 'downloading'; version: string; percent: number }
  | { state: 'downloaded'; version: string }
  | { state: 'error'; message: string; manual: boolean };

interface Bridge {
  info: AppInfo;
  storage: {
    getItem(key: string): string | null;
    setItem(key: string, value: string): Promise<boolean>;
    setItemSync(key: string, value: string): boolean;
    removeItem(key: string): Promise<boolean>;
  };
  openExternal(url: string): Promise<void>;
  showDataFolder(): Promise<string>;
  exportProject(folderName: string, files: Record<string, string>): Promise<{ ok: boolean; canceled?: boolean; path?: string; error?: string }>;
  checkForUpdates(): Promise<UpdateStatus>;
  installUpdate(): Promise<boolean>;
  onUpdateStatus(cb: (s: UpdateStatus) => void): () => void;
  onNavigate(cb: (route: string) => void): () => void;
  onCommand(cb: (name: string) => void): () => void;
}

declare global {
  interface Window {
    aiml?: Bridge;
    __amSetTheme?: (theme: 'dark' | 'light') => void;
    __amShowWhatsNew?: () => void;
  }
}

const bridge: Bridge | undefined = typeof window !== 'undefined' ? window.aiml : undefined;

export const isElectron = Boolean(bridge);
/** Running as the iOS or Android app. */
export const isMobileApp = isNativeApp;
/** Where saved progress lives, for sentences like "saved on this computer". */
export const savedWhere = isWebVersion ? 'in this browser' : isNativeApp ? 'on this device' : 'on this computer';
export const REPO_URL = 'https://github.com/DeanTerrizzi/AIMLify';

export const appInfo: AppInfo = bridge?.info ?? {
  version: __APP_VERSION__,
  platform: isNativeApp ? nativePlatform : 'web',
  arch: '',
  isPackaged: false,
  // `?demo` fills in a sample profile while developing. On the public site it would replace real progress.
  isScreenshot: !isWebVersion && typeof location !== 'undefined' && new URLSearchParams(location.search).has('demo'),
  repoUrl: REPO_URL,
};

/** The Mac app, whose window has no title bar of its own. */
export const isMac = appInfo.platform === 'darwin';
/** Shortcuts use ⌘ here, in the app or in a browser. */
export const usesCommandKey = isMac || (isWebVersion && /Mac|iPhone|iPad/.test(navigator.platform));

export function openExternal(url: string) {
  if (bridge) void bridge.openExternal(url);
  else window.open(url, '_blank', 'noopener,noreferrer');
}

export function showDataFolder() {
  if (bridge) void bridge.showDataFolder();
}

/** Desktop only: write a project into a new folder the learner picks. Returns null elsewhere. */
export function exportProjectToFolder(folderName: string, files: Record<string, string>) {
  return bridge ? bridge.exportProject(folderName, files) : null;
}

const RELEASES_API = 'https://api.github.com/repos/DeanTerrizzi/AIMLify/releases/latest';

/** True if version a is newer than version b (both "x.y.z"). */
export function isNewerVersion(a: string, b: string): boolean {
  const pa = a.split('.').map((n) => parseInt(n, 10) || 0);
  const pb = b.split('.').map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i++) if ((pa[i] ?? 0) !== (pb[i] ?? 0)) return (pa[i] ?? 0) > (pb[i] ?? 0);
  return false;
}

/** Mobile apps: look for a newer GitHub release. Android links straight to the APK. */
async function checkMobileRelease(manual: boolean): Promise<UpdateStatus> {
  try {
    const res = await fetch(RELEASES_API, { headers: { Accept: 'application/vnd.github+json' } });
    if (!res.ok) return { state: 'error', message: `GitHub returned HTTP ${res.status}`, manual };
    const release = (await res.json()) as { tag_name?: string; html_url?: string; assets?: { name: string; browser_download_url: string }[] };
    const latest = (release.tag_name ?? '').replace(/^v/, '');
    if (!latest || !isNewerVersion(latest, appInfo.version)) return { state: 'none', version: appInfo.version, manual };
    const apk = nativePlatform === 'android' ? release.assets?.find((a) => a.name.endsWith('.apk'))?.browser_download_url : undefined;
    return { state: 'available', version: latest, url: apk ?? release.html_url ?? `${REPO_URL}/releases/latest`, manual, canAutoInstall: false };
  } catch {
    return { state: 'error', message: 'Could not reach GitHub. Check your internet connection.', manual };
  }
}

export async function checkForUpdates(): Promise<UpdateStatus> {
  if (bridge) return bridge.checkForUpdates();
  if (isNativeApp) return checkMobileRelease(true);
  if (isWebVersion) return checkWebUpdate(appInfo.version, true);
  return { state: 'dev' };
}

/** Quiet start-up check for the mobile apps (the desktop app does its own in the main process, and browsers do too). */
export async function checkForUpdatesQuietly(): Promise<UpdateStatus | null> {
  if (!isNativeApp) return null;
  const status = await checkMobileRelease(false);
  return status.state === 'available' ? status : null;
}

export function installUpdate() {
  if (bridge) void bridge.installUpdate();
  else if (isWebVersion) installWebUpdate();
}

export function onUpdateStatus(cb: (s: UpdateStatus) => void): () => void {
  if (bridge) return bridge.onUpdateStatus(cb);
  return isWebVersion ? onWebUpdate(cb) : () => undefined;
}

export function onNavigate(cb: (route: string) => void): () => void {
  return bridge ? bridge.onNavigate(cb) : () => undefined;
}

export function onCommand(cb: (name: string) => void): () => void {
  return bridge ? bridge.onCommand(cb) : () => undefined;
}

/* ------------------------- zustand-compatible storage ------------------------ */

const pending = new Map<string, string>();
let timer: ReturnType<typeof setTimeout> | undefined;

function flush() {
  if (!bridge) return;
  for (const [k, v] of pending) void bridge.storage.setItem(k, v);
  pending.clear();
}

/** Durable storage: a JSON file in the app's data folder (Electron) or localStorage (browser). */
export const durableStorage = {
  getItem(name: string): string | null {
    if (bridge) return pending.get(name) ?? bridge.storage.getItem(name);
    try {
      return localStorage.getItem(name);
    } catch {
      return null;
    }
  },
  setItem(name: string, value: string) {
    if (!bridge) {
      try {
        localStorage.setItem(name, value);
      } catch {
        /* storage full or blocked */
      }
      mirrorToNative(name, value);
      return;
    }
    pending.set(name, value);
    clearTimeout(timer);
    timer = setTimeout(flush, 300);
  },
  removeItem(name: string) {
    pending.delete(name);
    if (bridge) void bridge.storage.removeItem(name);
    else {
      try {
        localStorage.removeItem(name);
      } catch {
        /* ignore */
      }
      mirrorToNative(name, null);
    }
  },
};

if (typeof window !== 'undefined') {
  window.addEventListener('beforeunload', () => {
    if (!bridge) return;
    for (const [k, v] of pending) bridge.storage.setItemSync(k, v);
    pending.clear();
  });
}
