import { defineConfig } from 'vitest/config';
import { fileURLToPath } from 'node:url';
import { lessonMetaPlugin } from './content-plugin.mts';

export default defineConfig({
  plugins: [lessonMetaPlugin()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  define: {
    __APP_VERSION__: JSON.stringify('test'),
  },
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    // Some tests read every formula or train small models. GitHub's machines take a few times longer than a laptop.
    testTimeout: 60000,
  },
});
