/**
 * Integration with the iOS and Android apps (Capacitor). On the desktop and on the web every
 * function here is a harmless no-op.
 *
 * Storage: the web code keeps using localStorage (synchronous, which zustand's persist needs), and
 * every write is mirrored to native Preferences (UserDefaults on iOS, SharedPreferences on
 * Android), which the OS never evicts. On start-up, anything missing from localStorage is restored
 * from that mirror before the app renders.
 */
import { Capacitor, SystemBars, SystemBarsStyle } from '@capacitor/core';

export const isNativeApp = Capacitor.isNativePlatform();
export const nativePlatform = Capacitor.getPlatform() as 'ios' | 'android' | 'web';

/** Keys whose values must survive WebView storage eviction. */
const MIRRORED = ['aimlify-progress', 'aimlify-projects'];
const pending = new Map<string, string>();
let timer: ReturnType<typeof setTimeout> | undefined;

/**
 * Load the Preferences plugin lazily. Returns the *module*, never the plugin itself: plugin proxies
 * answer to every property name, including `then`, so awaiting or returning one from an async
 * function makes JavaScript treat it as a promise and call a native method named "then".
 */
function preferencesModule() {
  return import('@capacitor/preferences');
}

/** Copy mirrored keys back into localStorage when the WebView lost them. Call before the store loads. */
export async function restoreNativeStorage(): Promise<void> {
  if (!isNativeApp) return;
  try {
    const { Preferences } = await preferencesModule();
    for (const key of MIRRORED) {
      if (localStorage.getItem(key) !== null) continue;
      const { value } = await Preferences.get({ key });
      if (value !== null) localStorage.setItem(key, value);
    }
  } catch {
    /* keep whatever localStorage has */
  }
}

async function flushMirror(): Promise<void> {
  clearTimeout(timer);
  if (!pending.size) return;
  const batch = [...pending];
  pending.clear();
  try {
    const { Preferences } = await preferencesModule();
    for (const [key, value] of batch) await Preferences.set({ key, value });
  } catch {
    /* best effort: localStorage still has the data */
  }
}

/** Mirror a localStorage write to native storage (debounced). */
export function mirrorToNative(key: string, value: string | null): void {
  if (!isNativeApp || !MIRRORED.includes(key)) return;
  if (value === null) {
    pending.delete(key);
    void preferencesModule()
      .then(({ Preferences }) => Preferences.remove({ key }))
      .catch(() => undefined);
    return;
  }
  pending.set(key, value);
  clearTimeout(timer);
  timer = setTimeout(() => void flushMirror(), 600);
}

/** Match the status-bar icons to the app theme. */
export function setNativeTheme(theme: 'dark' | 'light'): void {
  if (!isNativeApp) return;
  void SystemBars.setStyle({ style: theme === 'dark' ? SystemBarsStyle.Dark : SystemBarsStyle.Light }).catch(() => undefined);
}

/**
 * Hardware back button (Android), saving when the app goes to the background, and the
 * `native` CSS class used for app-only styling. `onBack` returns true if it handled the press.
 */
let shellReady = false;
export async function initNativeShell(onBack: () => boolean): Promise<void> {
  if (!isNativeApp || shellReady) return;
  shellReady = true;
  document.documentElement.classList.add('native', `native-${nativePlatform}`);
  try {
    const { App } = await import('@capacitor/app');
    void App.addListener('backButton', ({ canGoBack }) => {
      if (onBack()) return;
      if (canGoBack && window.location.hash !== '#/' && window.location.hash !== '') window.history.back();
      else void App.minimizeApp();
    });
    void App.addListener('pause', () => void flushMirror());
  } catch {
    /* plugin unavailable */
  }
}

/** Share a binary file (base64) through the system share sheet, e.g. an exported project's zip. */
export async function shareBinaryFile(fileName: string, base64: string, title: string): Promise<boolean> {
  if (!isNativeApp) return false;
  try {
    const [{ Filesystem, Directory }, { Share }] = await Promise.all([import('@capacitor/filesystem'), import('@capacitor/share')]);
    const written = await Filesystem.writeFile({ path: fileName, data: base64, directory: Directory.Cache });
    await Share.share({ title, url: written.uri, dialogTitle: title });
    return true;
  } catch (e) {
    return /cancel/i.test(String((e as Error)?.message ?? e));
  }
}

/** Share a text file through the system share sheet (Files, AirDrop, email, Drive…). */
export async function shareTextFile(fileName: string, contents: string, title: string): Promise<boolean> {
  if (!isNativeApp) return false;
  try {
    const [{ Filesystem, Directory, Encoding }, { Share }] = await Promise.all([import('@capacitor/filesystem'), import('@capacitor/share')]);
    const written = await Filesystem.writeFile({ path: fileName, data: contents, directory: Directory.Cache, encoding: Encoding.UTF8 });
    await Share.share({ title, url: written.uri, dialogTitle: title });
    return true;
  } catch (e) {
    // Dismissing the share sheet rejects with "Share canceled": not an error for the user.
    return /cancel/i.test(String((e as Error)?.message ?? e));
  }
}
