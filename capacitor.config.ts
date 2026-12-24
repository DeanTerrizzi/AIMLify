import type { CapacitorConfig } from '@capacitor/cli';

/**
 * Capacitor wraps the same web build (dist/) into native iOS and Android apps.
 * The desktop app (Electron) is unaffected.
 */
const config: CapacitorConfig = {
  appId: 'io.github.aimlify.app',
  appName: 'AIMLify',
  webDir: 'dist',
  backgroundColor: '#070b1a',
  android: {
    // Debugging the WebView is only allowed in debug builds.
    webContentsDebuggingEnabled: false,
  },
  ios: {
    // Safe areas are handled in CSS (env() / injected --safe-area-inset-* variables).
    contentInset: 'never',
    backgroundColor: '#070b1a',
  },
  plugins: {
    SystemBars: {
      insetsHandling: 'css',
      style: 'DARK',
    },
    LocalNotifications: {
      // A white silhouette: Android shows only the shape, in this colour.
      smallIcon: 'ic_stat_aimlify',
      iconColor: '#6366F1',
      presentationOptions: ['banner', 'list', 'sound'],
    },
  },
};

export default config;
