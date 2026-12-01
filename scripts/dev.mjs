// Development runner: Vite dev server (renderer, with HMR) + esbuild watch (main/preload) + Electron.
// Restarts Electron whenever the main or preload script is rebuilt.
import { createServer } from 'vite';
import { spawn, fork } from 'node:child_process';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');

const server = await createServer({ configFile: 'vite.config.mts' });
await server.listen();
const address = server.resolvedUrls?.local?.[0] ?? 'http://localhost:5173/';
console.log(`\n  Renderer running at ${address}\n`);

let electronProc = null;
let restarting = false;

function startElectron() {
  electronProc = spawn(electronBinary, ['.'], {
    stdio: 'inherit',
    env: { ...process.env, VITE_DEV_SERVER_URL: address },
  });
  electronProc.on('exit', () => {
    if (!restarting) {
      server.close();
      process.exit(0);
    }
  });
}

function restartElectron() {
  if (electronProc) {
    restarting = true;
    electronProc.once('exit', () => {
      restarting = false;
      startElectron();
    });
    electronProc.kill();
  } else {
    startElectron();
  }
}

const builder = fork('scripts/build-electron.mjs', ['--watch'], { stdio: 'inherit' });
let first = true;
builder.on('message', (msg) => {
  if (msg !== 'rebuilt') return;
  if (first) {
    first = false;
    startElectron();
  } else {
    console.log('  Main process changed, restarting Electron...');
    restartElectron();
  }
});

process.on('SIGINT', () => {
  builder.kill();
  electronProc?.kill();
  server.close();
  process.exit(0);
});
