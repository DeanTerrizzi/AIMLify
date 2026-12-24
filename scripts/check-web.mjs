// Checks the browser version the way a visitor meets it: a plain browser window (no desktop bridge) on a local server
// that behaves like GitHub Pages, under /AIMLify/. It goes through the first visit, coding offline, a lesson that
// isn't saved, saving everything, an update, a page left open across an update, and two tabs at once.
// Nothing here touches your real progress: every window has its own temporary, in-memory profile.
//
// Usage: npm run check:web          (builds the site twice: as it is, and as a later release to update to)
//        node scripts/check-web.mjs --keep-builds   (reuses dist-web/ and the last "later release")
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { gzipSync } from 'node:zlib';

const root = path.resolve(import.meta.dirname, '..');
const NOW = path.join(root, 'dist-web');
const LATER = path.join(root, 'node_modules/.cache/check-web-later');
const LATER_VERSION = '99.0.0';

if (!process.versions.electron) {
  if (!process.argv.includes('--keep-builds')) {
    const build = (args, env) => {
      const r = spawnSync(process.execPath, [path.join(root, 'node_modules/vite/bin/vite.js'), 'build', '--mode', 'web', '--logLevel', 'warn', ...args], { cwd: root, stdio: 'inherit', env: { ...process.env, ...env } });
      if (r.status) process.exit(r.status);
    };
    build([], {});
    build(['--outDir', LATER], { AIML_VERSION: LATER_VERSION });
  }
  if (!existsSync(NOW) || !existsSync(LATER)) throw new Error('Run without --keep-builds first');
  const electron = createRequire(import.meta.url)('electron');
  const child = spawn(electron, [import.meta.filename], { cwd: root, stdio: 'inherit' });
  const limit = setTimeout(() => {
    console.log('FAIL  the check took more than five minutes, so it was stopped');
    child.kill('SIGKILL');
  }, 300_000);
  child.on('exit', (code) => {
    clearTimeout(limit);
    process.exit(code ?? 1);
  });
} else {
  const { app, BrowserWindow } = await import('electron');
  const profile = mkdtempSync(path.join(os.tmpdir(), 'aimlify-web-'));
  app.setPath('userData', profile);
  app.on('window-all-closed', () => undefined);
  // Not awaited: Electron only becomes ready once this file has finished loading.
  void app.whenReady().then(async () => {
    const code = await main(BrowserWindow).catch((error) => {
      console.error(error);
      return 1;
    });
    rmSync(profile, { recursive: true, force: true });
    app.exit(code);
  });
}

/* ---------------------------- A stand-in for GitHub Pages --------------------------- */

function pagesServer() {
  const TYPES = { html: 'text/html; charset=utf-8', js: 'application/javascript; charset=utf-8', css: 'text/css; charset=utf-8', json: 'application/json; charset=utf-8', webmanifest: 'application/manifest+json', png: 'image/png', woff2: 'font/woff2', wasm: 'application/wasm', zip: 'application/zip' };
  const PACKED = /\.(html|js|css|json|webmanifest|wasm)$/;
  const packed = new Map();
  let port = 0;
  let server;
  const site = {
    dir: NOW,
    /** Bytes sent since the last reset. */
    sent: 0,
    get url() {
      return `http://localhost:${port}/AIMLify/`;
    },
    async start() {
      server = createServer((req, res) => {
        const { pathname } = new URL(req.url, 'http://x');
        const rel = pathname.startsWith('/AIMLify/') ? decodeURIComponent(pathname.slice('/AIMLify/'.length)) || 'index.html' : '';
        const file = path.join(site.dir, rel);
        if (!rel || rel.includes('..') || !existsSync(file) || !statSync(file).isFile()) {
          res.writeHead(404, { 'Content-Type': 'text/html; charset=utf-8' }).end('<h1>404</h1>');
          return;
        }
        const data = readFileSync(file);
        const etag = `"${createHash('md5').update(data).digest('hex')}"`;
        const headers = { 'Content-Type': TYPES[rel.split('.').pop()] ?? 'application/octet-stream', 'Cache-Control': 'max-age=600', ETag: etag };
        if (req.headers['if-none-match'] === etag) {
          res.writeHead(304, headers).end();
          return;
        }
        let body = data;
        if (PACKED.test(rel)) {
          if (!packed.has(etag)) packed.set(etag, gzipSync(data));
          body = packed.get(etag);
          headers['Content-Encoding'] = 'gzip';
        }
        site.sent += body.length;
        res.writeHead(200, headers).end(body);
      });
      await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve));
      port = server.address().port;
    },
    /** Like losing the connection: nothing answers any more. */
    async stop() {
      const closed = new Promise((resolve) => server.close(resolve));
      server.closeAllConnections();
      await closed;
    },
  };
  return site;
}

/* ------------------------------------- The visit ------------------------------------ */

/** Helpers that every snippet run in the page can use. */
const HELPERS = `
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (what, fn, seconds = 15) => {
  for (let i = 0; i < seconds * 10; i++) { const v = await fn(); if (v) return v; await sleep(100); }
  const main = document.querySelector('main')?.innerText.replace(/\\s+/g, ' ') ?? document.body.innerText;
  throw new Error('waited too long for ' + what + '; the page says: ' + main.slice(0, 200) + ' … ' + main.slice(-300));
};
const text = () => document.body.innerText;
const button = (re, from = document) => [...from.querySelectorAll('button')].find((b) => re.test(b.textContent));
const says = (re, seconds) => until(String(re), () => re.exec(text())?.[0], seconds);
const press = async (re, from) => (await until('button ' + re, () => { const b = button(re, from); return b && !b.disabled && b; })).click();
const go = (hash) => { location.hash = hash; };
const solve = async () => {
  const box = await until('an exercise', () => document.querySelector('[data-am=exercise]'));
  if (!button(/Load into editor/, box)) await press(/Solution/, box);
  await press(/Load into editor/, box);
  await sleep(300);
  await press(/Check solution/, box);
  return until('a test result', () => /All tests passed|A test failed|Your code raised an error|Python couldn’t start[^.]*/.exec(box.innerText)?.[0], 90);
};
`;

async function main(BrowserWindow) {
  const problems = [];

  const open = async (site, partition, hash = '') => {
    const win = new BrowserWindow({ show: false, width: 1280, height: 860, webPreferences: { partition, contextIsolation: true, sandbox: true, nodeIntegration: false, backgroundThrottling: false } });
    win.webContents.on('console-message', (d) => {
      // Failed requests are expected while the server is off; anything else in the console is a finding.
      if (d.level === 'error' && !/ERR_CONNECTION_REFUSED|ERR_FAILED|Failed to fetch|dynamically imported module|404 \(Not Found\)/.test(d.message)) problems.push(d.message.slice(0, 300));
    });
    await win.loadURL(site.url + hash);
    return win;
  };
  const RELOADED = 'the page reloaded';
  /** Run code in the page. If the page reloads meanwhile, its answer never comes, so that counts as an error. */
  const page = (win, js) => {
    let onReload;
    const reloaded = new Promise((_resolve, reject) => {
      onReload = () => reject(new Error(RELOADED));
      win.webContents.once('did-navigate', onReload);
    });
    return Promise.race([win.webContents.executeJavaScript(`(async () => { ${HELPERS} ${js} })()`), reloaded]).finally(() => win.webContents.off('did-navigate', onReload));
  };
  /** The same, for steps in which the app may reload itself: the code starts again in the new page. */
  const throughReloads = async (win, js) => {
    for (let i = 0; ; i++) {
      try {
        return await page(win, js);
      } catch (error) {
        if (error.message !== RELOADED || i === 3) throw error;
      }
    }
  };
  const reload = async (win) => {
    const loaded = new Promise((resolve, reject) => {
      win.webContents.once('did-finish-load', resolve);
      win.webContents.once('did-fail-load', (_e, _code, why) => reject(new Error(`the page didn't load: ${why}`)));
    });
    win.webContents.reload();
    await loaded;
  };

  let failed = 0;
  const check = async (what, fn) => {
    const t = Date.now();
    let limit;
    const tooLong = new Promise((_resolve, reject) => {
      limit = setTimeout(() => reject(new Error('no answer from the page within 90 seconds')), 90_000);
    });
    try {
      const detail = await Promise.race([fn(), tooLong]);
      console.log(`PASS  ${what}${detail ? `: ${detail}` : ''}  (${((Date.now() - t) / 1000).toFixed(1)} s)`);
    } catch (error) {
      failed++;
      console.log(`FAIL  ${what}\n      ${String(error?.message ?? error).slice(0, 700)}`);
    } finally {
      clearTimeout(limit);
    }
  };
  const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;
  const inCharge = `await until('the service worker', () => navigator.serviceWorker.controller);`;
  const version = `(() => { const v = /AIMLify v([\\d.]+)/.exec(text()); return v && v[1]; })()`;

  /** Someone who studies offline, then updates. */
  const offlineLearner = async () => {
    const site = pagesServer();
    await site.start();
    const a = await open(site, 'visitor-a');
    await check('First visit opens the welcome page', async () => {
      await page(a, `await says(/Welcome to/); await says(/saved in this browser/);`);
      return `${mb(site.sent)} downloaded`;
    });
    await check('The questions can be skipped, and the files the app needs are saved', async () => {
      await page(a, `await press(/Skip the questions/); await says(/Start your first lesson/); ${inCharge} await sleep(1500);`);
      if (site.sent > 3e6) throw new Error(`${mb(site.sent)} is too much for a first visit: does the shell in web-plugin.mts contain lessons?`);
      return `${mb(site.sent)} downloaded so far`;
    });
    await check('A coding exercise runs (downloads Python the first time)', async () => {
      site.sent = 0;
      const said = await page(a, `go('#/lesson/segmentation'); await until('the lesson', () => document.querySelector('[data-am=exercise]')); const before = text().includes('Downloading Python'); if (before) throw new Error('Python was downloaded before anyone used it'); return solve();`);
      if (!/passed/.test(said)) throw new Error(said);
      return `${mb(site.sent)} downloaded`;
    });
    await page(a, `await sleep(1500);`);

    await site.stop();
    await check('Offline: opens again on the same lesson, with its progress', async () => {
      await reload(a);
      await page(a, `await until('the lesson', () => document.querySelector('[data-am=exercise]')); const box = document.querySelector('[data-am=exercise]'); if (!/Passed/.test(box.innerText)) throw new Error('the exercise lost its Passed badge');`);
    });
    await check('Offline: the exercise still runs', async () => {
      const said = await page(a, `return solve();`);
      if (!/passed/.test(said)) throw new Error(said);
    });
    await check('Offline: every kind of page opens', async () => {
      return page(a, `
        const pages = { '#/': /Up next/, '#/learn': /Input Layer/, '#/practice': /Practice/, '#/labs': /Labs/, '#/projects': /Projects/, '#/exams': /Exams/, '#/interview': /Interview/, '#/flashcards': /Flashcards/, '#/path': /Path/, '#/library': /Library/, '#/glossary': /Glossary/, '#/profile': /Member since/, '#/settings': /Make it yours/, '#/whats-new': /What’s new/ };
        for (const [hash, re] of Object.entries(pages)) { go(hash); await sleep(250); await says(re, 5); if (/didn’t load|isn’t saved|ran into a problem/.test(text())) throw new Error(hash + ' did not open'); }
        return Object.keys(pages).length + ' pages';`);
    });
    await check('Offline: a lesson and a lab that aren’t saved say so', async () => {
      await page(a, `go('#/lesson/pandas-data'); await says(/You’re offline, and this lesson isn’t saved in this browser yet/); go('#/labs/nn-playground'); await says(/You’re offline, and this lab isn’t saved in this browser yet/);`);
    });
    await site.start();
    await check('Online again: that lesson opens', async () => {
      await throughReloads(a, `go('#/lesson/pandas-data'); await until('the lesson', () => document.querySelector('[data-am=exercise]'));`);
    });
    await check('Settings saves everything', async () => {
      site.sent = 0;
      await page(a, `go('#/settings'); await press(/Save everything/); await says(/All in this browser \\(\\d+ MB\\)/, 60);`);
      return `${mb(site.sent)} downloaded`;
    });

    await site.stop();
    await check('Offline: lessons, labs and projects that were never opened', async () => {
      await reload(a);
      return page(a, `
        for (const id of ['attention-intro', 'message-passing', 'chain-of-thought', 'replication', 'diffusion-models']) { go('#/lesson/' + id); await sleep(200); await until('lesson ' + id, () => document.querySelectorAll('.prose-am').length > 1 && !/isn’t saved/.test(text()), 10); }
        for (const id of ['nn-playground', 'tokenizer', 'kmeans']) { go('#/labs/' + id); await sleep(400); await until('lab ' + id, () => document.querySelector('main canvas, main svg.lab, main input[type=range], main svg') && !/isn’t saved/.test(text()), 10); }
        go('#/projects/minigrad/step/tensor'); await press(/Run the tests/); await says(/tests passed|This code needs [^.]*/, 60);
        return 'the project says: ' + /\\d+ of \\d+ tests passed|All \\d+ tests passed|This code needs [^.]*/.exec(text())[0];`);
    });
    await site.start();

    site.dir = LATER;
    await check('A new release is offered, and taken with one click', async () => {
      site.sent = 0;
      const old = await page(a, `go('#/settings'); return until('the version', () => ${version});`);
      await page(a, `await press(/Check for updates/); await says(/AIMLify ${LATER_VERSION} is ready — reload/, 60);`);
      const now = await throughReloads(a, `button(/Reload now/)?.click(); return until('the new version', () => { const v = ${version}; return v === '${LATER_VERSION}' && v; });`);
      return `${old} → ${now}, ${mb(site.sent)} downloaded`;
    });
    await site.stop();
    await check('After the update: progress is kept, and everything still works offline', async () => {
      await reload(a);
      return page(a, `go('#/lesson/segmentation'); await until('the badge', () => /Passed/.test(document.querySelector('[data-am=exercise]')?.innerText ?? '')); for (const id of ['transformer-architecture', 'clip']) { go('#/lesson/' + id); await sleep(200); await until('lesson ' + id, () => document.querySelectorAll('.prose-am').length > 1, 10); } go('#/settings'); return says(/All in this browser \\(\\d+ MB\\)/);`);
    });
  };

  /** Someone who follows a link, leaves the page open while a new release comes out, and opens a second tab. */
  const tabKeeper = async () => {
    const site = pagesServer();
    await site.start();
    const b = await open(site, 'visitor-b', '#/lesson/attention-intro');
    await check('A link to a lesson opens that lesson after the welcome page', async () => {
      await page(b, `await press(/Skip the questions/); await until('the lesson', () => document.querySelectorAll('.prose-am').length > 1); if (!location.hash.includes('attention-intro')) throw new Error('went to ' + location.hash); ${inCharge} await sleep(1500);`);
    });
    site.dir = LATER;
    await check('A page left open across a release moves to it by itself', async () => {
      await page(b, `go('#/lesson/replication');`);
      // The lesson's text hasn't changed, so it opens; the lab in it is a file that the new release has replaced.
      await throughReloads(b, `await until('the lab', () => /Replication/.test(document.querySelector('h1')?.innerText) && document.querySelector('[data-am=widget] input[type=range]'), 20);`);
      return page(b, `go('#/settings'); return 'now on ' + (await until('the new version', () => { const v = ${version}; return v === '${LATER_VERSION}' && v; }));`);
    });

    const c = await open(site, 'visitor-b', '#/settings');
    await check('Two tabs share progress instead of overwriting each other', async () => {
      await page(c, `await says(/Make it yours/);`);
      const xp = `(() => /(\\d+) \\/ \\d+ XP/.exec(document.querySelector('aside').innerText)[1])()`;
      const before = await page(c, `return ${xp};`);
      await page(b, `go('#/labs/kmeans'); await sleep(800); (await until('a control', () => document.querySelector('main input[type=range]'))).click(); await until('the XP', () => ${xp} !== '${before}');`);
      const after = await page(c, `await sleep(500); return ${xp};`);
      if (Number(after) <= Number(before)) throw new Error(`the other tab still shows ${after} XP (was ${before})`);
      return `${before} → ${after} XP`;
    });

    if (process.env.AIML_WEB_SHOT) writeFileSync(process.env.AIML_WEB_SHOT, (await c.webContents.capturePage()).toPNG());
  };

  await Promise.all([offlineLearner(), tabKeeper()]);
  await check('No errors in the browser console', async () => {
    if (problems.length) throw new Error([...new Set(problems)].join('\n      '));
  });
  console.log(failed ? `\n${failed} check(s) failed` : '\nEverything passed');
  return failed ? 1 : 0;
}
