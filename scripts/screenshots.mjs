// Captures screenshots of every main screen using a throwaway demo profile (your real progress is untouched).
// Usage: npm run screenshots [output-dir]   — runs a production build first.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');
const out = path.resolve(process.argv[2] ?? 'screenshots');

const child = spawn(electronBinary, ['.'], { stdio: 'inherit', env: { ...process.env, AIML_SCREENSHOT_DIR: out } });
child.on('exit', (code) => {
  console.log(`Screenshots written to ${out}`);
  process.exit(code ?? 0);
});
