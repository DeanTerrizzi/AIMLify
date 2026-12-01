// Bundles the Electron main + preload scripts (TypeScript) into CommonJS with esbuild.
import * as esbuild from 'esbuild';

const watch = process.argv.includes('--watch');

/** @type {import('esbuild').BuildOptions} */
const options = {
  entryPoints: ['electron/main.ts', 'electron/preload.ts'],
  bundle: true,
  platform: 'node',
  target: 'node22',
  format: 'cjs',
  outdir: 'dist-electron',
  outExtension: { '.js': '.cjs' },
  external: ['electron', 'electron-updater'],
  sourcemap: true,
  logLevel: 'info',
};

if (watch) {
  const ctx = await esbuild.context({
    ...options,
    plugins: [
      {
        name: 'notify',
        setup(build) {
          build.onEnd((result) => {
            if (result.errors.length === 0 && process.send) process.send('rebuilt');
          });
        },
      },
    ],
  });
  await ctx.watch();
} else {
  await esbuild.build(options);
}
