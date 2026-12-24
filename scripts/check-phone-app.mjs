// Checks what only the phone apps do, without a phone: the built app runs in a phone-sized window with a small
// stand-in for Android that answers the way Capacitor's bridge does and remembers what it was asked. It goes
// through bringing progress over from a computer, combining it, undoing that, sharing a backup, and reminders.
// The real thing runs in an emulator on GitHub (scripts/mobile/android-smoke.sh).
//
// Usage: npm run check:phone-app   (builds first; `node scripts/check-phone-app.mjs` uses the last build)
//        SHOTS=<folder> saves pictures of each step.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const dist = path.join(root, 'dist');

if (!process.versions.electron) {
  if (!existsSync(path.join(dist, 'index.html'))) throw new Error('Build the app first: npm run build');
  const child = spawn(createRequire(import.meta.url)('electron'), [import.meta.filename], { cwd: root, stdio: 'inherit' });
  const limit = setTimeout(() => {
    console.log('FAIL  the check took more than two minutes, so it was stopped');
    child.kill('SIGKILL');
  }, 120_000);
  child.on('exit', (code) => {
    clearTimeout(limit);
    process.exit(code ?? 1);
  });
} else {
  const { app, BrowserWindow } = await import('electron');
  const profile = mkdtempSync(path.join(os.tmpdir(), 'aimlify-phone-app-'));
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

/* -------------------------------- A stand-in for Android -------------------------------- */

/** Runs in the page before the app. Everything crosses this bridge as JSON, as it does on a phone. */
function phone() {
  const methods = {
    LocalNotifications: ['schedule', 'cancel', 'createChannel', 'checkPermissions', 'requestPermissions', 'removeAllDeliveredNotifications', 'addListener', 'removeListener'],
    Preferences: ['get', 'set', 'remove'],
    App: ['addListener', 'removeListener', 'minimizeApp'],
    Filesystem: ['writeFile'],
    Share: ['share'],
    SystemBars: ['setStyle'],
  };
  const state = (window.phone = { permission: 'prompt', answer: 'granted', pending: {}, channels: [], asked: 0, saved: {}, files: {}, shared: [], listeners: {}, unknown: [] });
  const answers = {
    'LocalNotifications.checkPermissions': () => ({ display: state.permission }),
    'LocalNotifications.requestPermissions': () => {
      state.asked++;
      state.permission = state.answer;
      return { display: state.permission };
    },
    'LocalNotifications.createChannel': (c) => void state.channels.push(c),
    'LocalNotifications.cancel': ({ notifications }) => notifications.forEach((n) => delete state.pending[n.id]),
    'LocalNotifications.schedule': ({ notifications }) => {
      if (state.permission !== 'granted') throw new Error('Android would ask for permission here');
      for (const n of notifications) state.pending[n.id] = n;
      return { notifications: notifications.map(({ id }) => ({ id })) };
    },
    'LocalNotifications.removeAllDeliveredNotifications': () => undefined,
    'Preferences.get': ({ key }) => ({ value: state.saved[key] ?? null }),
    'Preferences.set': ({ key, value }) => void (state.saved[key] = value),
    'Preferences.remove': ({ key }) => void delete state.saved[key],
    'Filesystem.writeFile': ({ path: name, data }) => {
      state.files[name] = data;
      return { uri: `file:///cache/${name}` };
    },
    'Share.share': (o) => void state.shared.push(o),
    'SystemBars.setStyle': () => undefined,
    'App.minimizeApp': () => undefined,
  };
  window.androidBridge = {};
  window.Capacitor = {
    PluginHeaders: Object.entries(methods).map(([name, list]) => ({ name, methods: list.map((m) => ({ name: m, rtype: m === 'addListener' ? 'callback' : 'promise' })) })),
    nativePromise: async (plugin, method, options) => {
      const answer = answers[`${plugin}.${method}`];
      if (!answer) return void state.unknown.push(`${plugin}.${method}`);
      return JSON.parse(JSON.stringify(answer(JSON.parse(JSON.stringify(options ?? {}))) ?? {}));
    },
    nativeCallback: (plugin, method, { eventName }, callback) => {
      state.listeners[`${plugin}.${eventName}`] = callback;
      return Promise.resolve(`${plugin}.${eventName}`);
    },
  };
}

/* -------------------------------------- The check -------------------------------------- */

const HELPERS = `
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (what, fn, seconds = 15) => {
  for (let i = 0; i < seconds * 10; i++) { const v = await fn(); if (v) return v; await sleep(100); }
  throw new Error('waited too long for ' + what + '; the page says: ' + document.body.innerText.replace(/\\s+/g, ' ').slice(-500));
};
const text = () => document.body.innerText;
const button = (re, from = document) => [...from.querySelectorAll('button')].find((b) => re.test(b.textContent));
const says = (re, seconds) => until(String(re), () => re.exec(text())?.[0], seconds);
const press = async (re, from) => (await until('button ' + re, () => { const b = button(re, from); return b && !b.disabled && b; })).click();
const dialog = () => document.querySelector('[role=dialog]');
const rows = () => Object.fromEntries([...dialog().querySelectorAll('tbody tr')].map((r) => [r.querySelector('th').textContent, [...r.querySelectorAll('td')].map((c) => c.textContent)]));
const choose = async (json) => {
  const input = await until('the file picker', () => document.querySelector('input[type=file]'));
  const files = new DataTransfer();
  files.items.add(new File([typeof json === 'string' ? json : JSON.stringify(json)], 'backup.json'));
  input.files = files.files;
  input.dispatchEvent(new Event('change', { bubbles: true }));
};
const saved = () => JSON.parse(localStorage.getItem('aimlify-progress')).state;
const day = (n) => { const d = new Date(); d.setDate(d.getDate() + n); return d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0'); };
`;

const daysAgo = (n) => {
  const d = new Date();
  d.setDate(d.getDate() - n);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};
/** What a computer running 0.5.0 would have exported. */
const fromComputer = () => ({
  app: 'aimlify',
  exportedAt: new Date().toISOString(),
  data: {
    schema: 1,
    profile: { name: 'Robin', avatar: '🦊', experience: 'some', role: 'ml-engineer', dailyGoal: 60, onboarded: true, createdAt: '2026-12-13T09:00:00.000Z' },
    xp: 260,
    dailyXp: { [daysAgo(1)]: 160, [daysAgo(2)]: 100 },
    lessons: { 'what-is-ml': { completedAt: '2026-12-20T09:00:00.000Z', score: 2, total: 4 }, 'matrices-transformations': { completedAt: '2026-12-21T09:00:00.000Z', score: 3, total: 4 } },
    labs: { 'gradient-descent': '2026-12-21T09:10:00.000Z' },
    streak: { current: 2, best: 6, lastDate: daysAgo(1) },
    settings: { theme: 'dark', sound: false, reduceMotion: true, confetti: false },
    projectWork: {},
  },
});

async function main(BrowserWindow) {
  const TYPES = { html: 'text/html; charset=utf-8', js: 'application/javascript', css: 'text/css', json: 'application/json', woff2: 'font/woff2', wasm: 'application/wasm' };
  const server = createServer((req, res) => {
    const name = decodeURIComponent(new URL(req.url, 'http://x').pathname.slice(1)) || 'index.html';
    if (name === 'phone.js') return res.writeHead(200, { 'Content-Type': TYPES.js }).end(`(${phone})();`);
    const file = path.join(dist, name);
    if (name.includes('..') || !existsSync(file) || !statSync(file).isFile()) return res.writeHead(404).end();
    const data = readFileSync(file);
    const body = name === 'index.html' ? data.toString().replace('<head>', '<head><script src="/phone.js"></script>') : data;
    return res.writeHead(200, { 'Content-Type': TYPES[name.split('.').pop()] ?? 'application/octet-stream' }).end(body);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));

  const win = new BrowserWindow({ show: false, width: 390, height: 844, useContentSize: true, webPreferences: { partition: 'phone', sandbox: true, backgroundThrottling: false } });
  const problems = [];
  win.webContents.on('console-message', (e) => {
    if (e.level === 'error') problems.push(e.message);
  });
  await win.loadURL(`http://localhost:${server.address().port}/`);
  const page = (code) => win.webContents.executeJavaScript(`(async () => { ${HELPERS}\n${code}\n})()`);
  const shot = async (name) => {
    if (!process.env.SHOTS) return;
    mkdirSync(process.env.SHOTS, { recursive: true });
    await new Promise((r) => setTimeout(r, 350));
    const image = await win.webContents.capturePage();
    writeFileSync(path.join(process.env.SHOTS, `${name}.png`), (image.getSize().width > 390 ? image.resize({ width: 390 }) : image).toPNG());
  };
  let failed = 0;
  const check = async (what, run) => {
    try {
      await run();
      console.log(`ok    ${what}`);
    } catch (error) {
      failed++;
      console.log(`FAIL  ${what}\n      ${error.message ?? error}`);
      await shot(`fail-${failed}`);
    }
  };
  const equal = (what, got, want) => {
    if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
  };
  const file = JSON.stringify(fromComputer());

  await check('A new phone takes over the progress from a computer', async () => {
    await page(`await says(/Already learning on another device/)`);
    await shot('1-welcome');
    equal('any file can be picked on Android', await page(`return document.querySelector('input[type=file]').accept`), '');
    await page(`await choose('{"app":"other"}'); await says(/isn’t an AIMLify backup/); await choose(${file}); await until('the dialog', dialog)`);
    await shot('2-welcome-import');
    equal('the summary', await page(`return rows()`), { XP: ['260'], Lessons: ['2'], 'Problems solved': ['0'], Exercises: ['0'], 'Project steps': ['0'], Flashcards: ['0'], 'Best streak (days)': ['6'] });
    await page(`await press(/Use this progress/); await says(/Welcome back, Robin/)`);
    equal('progress', await page(`await sleep(700); const s = saved(); return [s.profile.name, Object.keys(s.lessons).length, s.xp > 260, s.ledger.earlier, s.streak.current]`), ['Robin', 2, true, { [daysAgo(1)]: 160, [daysAgo(2)]: 100 }, 2]);
  });

  await check('Home offers reminders once there’s a streak, and asks Android for permission only then', async () => {
    await page(`location.hash = '#/'; await says(/Want a reminder on days you haven’t studied yet/)`);
    await shot('3-offer');
    equal('asked', await page(`return phone.asked`), 0);
    await page(`await press(/Remind me/); await says(/Reminders are on for/)`);
    const got = await page(`await until('the plan', () => Object.keys(phone.pending).length); return { asked: phone.asked, channel: phone.channels[0], plan: Object.values(phone.pending) }`);
    equal('asked', got.asked, 1);
    equal('channel', [got.channel.id, got.channel.importance], ['study-reminders', 3]);
    for (const n of got.plan) {
      // The plugin reads this exact date format, and opens a settings screen for exact alarms.
      if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/.test(n.schedule.at) || new Date(n.schedule.at) <= new Date()) throw new Error(`bad time ${n.schedule.at}`);
      equal('options', [n.isExactNotification, n.schedule.allowWhileIdle, n.channelId, typeof n.extra.route], [false, true, 'study-reminders', 'string']);
    }
    equal('the offer is gone', await page(`return /Want a reminder/.test(text())`), false);
  });

  await check('Settings changes the time, notices missing permission, and turns reminders off', async () => {
    await page(`location.hash = '#/settings'; const t = await until('the time', () => document.querySelector('input[type=time]'));
      t.scrollIntoView({ block: 'center' });
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(t, '07:30'); t.dispatchEvent(new Event('input', { bubbles: true }));
      await until('the new time', () => Object.values(phone.pending).every((n) => { const d = new Date(n.schedule.at); return d.getHours() === 7 && d.getMinutes() === 30; }))`);
    await shot('4-settings');
    await page(`phone.permission = 'denied'; document.dispatchEvent(new Event('visibilitychange')); await says(/Notifications are turned off for AIMLify/)`);
    await shot('5-settings-blocked');
    await page(`await press(/Study reminders/); await until('no reminders', () => !Object.keys(phone.pending).length);
      phone.answer = 'denied'; await press(/Study reminders/); await says(/Notifications are turned off/)`);
    equal('still off', await page(`return saved().settings.reminders`), false);
  });

  await check('A tap on a reminder opens its page', async () => {
    await page(`phone.listeners['LocalNotifications.localNotificationActionPerformed']({ actionId: 'tap', notification: { extra: { route: '/flashcards/review' } } }); await until('the cards', () => location.hash === '#/flashcards/review')`);
  });

  await check('Combining keeps both, counts nothing twice, and can be undone', async () => {
    const other = fromComputer();
    other.data.xp += 90;
    other.data.dailyXp[daysAgo(0)] = 90;
    other.data.lessons['exponents-logs'] = { completedAt: new Date().toISOString(), score: 1, total: 4 };
    const before = await page(`location.hash = '#/settings'; await until('settings', () => button(/Import progress/)); return saved()`);
    await page(`await choose(${JSON.stringify(JSON.stringify(other))}); await until('the dialog', dialog)`);
    await shot('6-combine');
    const table = await page(`return rows()`);
    equal('lessons', table.Lessons, ['2', '3', '3']);
    equal('XP', table.XP, [before.xp, 350, before.xp + 90].map((x) => x.toLocaleString('en-US')));
    await page(`await press(/Use only the file/); await says(/Replace your progress here/)`);
    await shot('7-replace');
    await page(`await press(/Back/); await press(/^\\s*Combine/); await says(/Progress combined/); await sleep(500)`);
    equal('after', await page(`const s = saved(); return [Object.keys(s.lessons).length, s.profile.name, s.streak.current]`), [3, 'Robin', 3]);
    await page(`await choose(${JSON.stringify(JSON.stringify(other))}); await says(/Everything in this file is already here/)`);
    await shot('8-nothing-new');
    await page(`await press(/Close/, dialog()); await press(/Undo it/); await until('the question', dialog)`);
    await shot('9-undo');
    await page(`await press(/Undo the import/, dialog()); await says(/Import undone/); await sleep(500)`);
    equal('undone', await page(`const s = saved(); return [s.xp, Object.keys(s.lessons).length, s.device]`), [before.xp, 2, before.device]);
  });

  await check('Export hands Android a file that holds everything', async () => {
    const shared = await page(`await press(/Export progress/); await until('the share sheet', () => phone.shared.length); return { ...phone.shared[0], file: Object.entries(phone.files)[0] }`);
    const [name, contents] = shared.file;
    if (!/^aimlify-progress-\d{4}-\d\d-\d\d\.json$/.test(name) || !shared.url.endsWith(name)) throw new Error(`unexpected file ${name}, ${shared.url}`);
    const { data } = JSON.parse(contents);
    equal('contents', [data.profile.name, Object.keys(data.lessons).length, 'device' in data, typeof data.projectWork], ['Robin', 2, false, 'object']);
  });

  await check('Progress is also kept in Android’s own storage, and nothing went wrong on the way', async () => {
    equal('mirrored', await page(`await until('the copy', () => phone.saved['aimlify-progress']); return JSON.parse(phone.saved['aimlify-progress']).state.profile.name`), 'Robin');
    equal('unanswered calls', await page(`return phone.unknown`), []);
    equal('errors', problems, []);
  });

  server.close();
  console.log(failed ? `\n${failed} failed` : '\nThe phone-only parts work.');
  return failed ? 1 : 0;
}
