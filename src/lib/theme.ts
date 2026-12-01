import { useEffect, useSyncExternalStore } from 'react';
import { setNativeTheme } from '@/lib/native';
import { useProgress } from '@/store/progress';

function systemDark() {
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? true;
}

let override: 'dark' | 'light' | null = null;
const listeners = new Set<() => void>();

function subscribe(fn: () => void) {
  listeners.add(fn);
  const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
  mq?.addEventListener('change', fn);
  return () => {
    listeners.delete(fn);
    mq?.removeEventListener('change', fn);
  };
}

/** The resolved theme ("system" mapped to the OS preference). */
export function useTheme(): 'dark' | 'light' {
  const setting = useProgress((s) => s.settings.theme);
  const sys = useSyncExternalStore(subscribe, () => (override ?? (systemDark() ? 'dark' : 'light')));
  if (override) return override;
  return setting === 'system' ? sys : setting;
}

/** Applies the theme class to <html>. */
export function useApplyTheme() {
  const theme = useTheme();
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#070b1a' : '#f3f6fd');
    setNativeTheme(theme);
  }, [theme]);
  useEffect(() => {
    // Used by the screenshot tour to force a theme.
    window.__amSetTheme = (t) => {
      override = t;
      listeners.forEach((f) => f());
    };
  }, []);
  return theme;
}
