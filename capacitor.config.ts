import type { CapacitorConfig } from '@capacitor/cli';

/**
 * Capacitor wraps the same web build (dist/) into native iOS and Android apps.
 * The desktop app (Electron) is unaffected.
 */
const config: CapacitorConfig = {
  appId: 'io.github.aimlify.app',
  appName: 'AIMLify',
  webDir: 'dist',
  backgroundColor: '#0c0a1d',
  android: {
    // Debugging the WebView is only allowed in debug builds.
    webContentsDebuggingEnabled: false,
  },
  ios: {
    // Safe areas are handled in CSS (env() / injected --safe-area-inset-* variables).
    contentInset: 'never',
    backgroundColor: '#0c0a1d',
  },
  plugins: {
    SystemBars: {
      insetsHandling: 'css',
      style: 'DARK',
    },
  },
};

export default config;
