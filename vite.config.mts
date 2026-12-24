import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath } from 'node:url';
import pkg from './package.json' with { type: 'json' };
import { lessonMetaPlugin } from './content-plugin.mts';
import { pythonRuntimePlugin } from './python-plugin.mts';
import { webPlugin } from './web-plugin.mts';

// check-web.mjs builds a second "release" with this to test updates.
const version = process.env.AIML_VERSION ?? pkg.version;

/** `--mode web` builds the browser version into dist-web/ (see web-plugin.mts); otherwise the apps' files go to dist/. */
export default defineConfig(({ mode }) => ({
  base: './',
  plugins: [lessonMetaPlugin(), pythonRuntimePlugin(), react(), tailwindcss(), webPlugin(version)],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  define: {
    __APP_VERSION__: JSON.stringify(version),
  },
  server: {
    port: 5173,
    strictPort: true,
  },
  worker: {
    format: 'es',
  },
  build: {
    outDir: mode === 'web' ? 'dist-web' : 'dist',
    emptyOutDir: true,
    // The apps bring a recent browser engine with them; the browser version supports what Vite supports by default.
    target: mode === 'web' ? 'baseline-widely-available' : 'esnext',
    chunkSizeWarningLimit: 3000,
  },
}));
