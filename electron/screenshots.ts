import { app, type BrowserWindow } from 'electron';
import fs from 'node:fs';
import path from 'node:path';

interface Shot {
  name: string;
  hash: string;
  wait?: number;
  /** Optional CSS selector to scroll into view before capturing. */
  scrollTo?: string;
  /** Optional JS snippet executed in the page before capturing. */
  js?: string;
  theme?: 'dark' | 'light';
  /** Cut off (true) or restore (false) the internet connection before this shot. */
  offline?: boolean;
  /** Reload the page first, so nothing is left over in memory from earlier shots. */
  reload?: boolean;
}

const DEFAULT_SHOTS: Shot[] = [
  { name: 'home', hash: '#/' },
  { name: 'learn', hash: '#/learn' },
  { name: 'track', hash: '#/learn/hidden-layers' },
  { name: 'lesson', hash: '#/lesson/attention-intro', wait: 2200 },
  { name: 'practice', hash: '#/practice' },
  { name: 'labs', hash: '#/labs' },
  { name: 'lab', hash: '#/labs/nn-playground', wait: 1800 },
  { name: 'projects', hash: '#/projects' },
  { name: 'project', hash: '#/projects/minigrad/step/nn', wait: 2200 },
  { name: 'exams', hash: '#/exams' },
  { name: 'readiness', hash: '#/profile', scrollTo: '#readiness' },
  { name: 'interview', hash: '#/interview' },
  { name: 'flashcards', hash: '#/flashcards' },
  { name: 'profile', hash: '#/profile' },
];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function runScreenshotTour(win: BrowserWindow, outDir: string) {
  let shots = DEFAULT_SHOTS;
  if (process.env.AIML_SHOTS) {
    try {
      shots = JSON.parse(process.env.AIML_SHOTS) as Shot[];
    } catch {
      /* keep defaults */
    }
  }
  fs.mkdirSync(outDir, { recursive: true });
  // Surface renderer problems in the terminal so tours double as smoke tests.
  win.webContents.on('console-message', (details) => {
    if (details.level === 'error' || details.level === 'warning') {
      console.log(`[renderer ${details.level}] ${details.message.slice(0, 300)}`);
    }
  });
  await sleep(1500);
  // AIML_TOUCH=1 emulates a touch screen (pointer: coarse), for checking phone-only UI such as the code keys.
  // AIML_CPU_THROTTLE=4 slows the CPU about as much as a mid-range phone (6 for a low-end one), for timing start-up;
  // a shot's `js` can then read `performance` and print it with console.warn.
  const touch = process.env.AIML_TOUCH === '1';
  const throttle = Number(process.env.AIML_CPU_THROTTLE ?? 0);
  if (touch || throttle > 1) {
    try {
      win.webContents.debugger.attach('1.3');
      if (touch) {
        await win.webContents.debugger.sendCommand('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
        await win.webContents.debugger.sendCommand('Emulation.setEmitTouchEventsForMouse', { enabled: true, configuration: 'mobile' });
        // The tour window usually isn't the focused app; emulate focus so focus events fire.
        await win.webContents.debugger.sendCommand('Emulation.setFocusEmulationEnabled', { enabled: true });
      }
      if (throttle > 1) await win.webContents.debugger.sendCommand('Emulation.setCPUThrottlingRate', { rate: throttle });
      win.webContents.reload();
      await sleep(2500 * Math.max(1, throttle / 2));
    } catch (err) {
      console.error('emulation failed:', err);
    }
  }
  // Session.enableNetworkEmulation doesn't reach requests made by web workers (such as Python's), so an offline
  // shot cancels every http(s) request instead. The app's own files use the app:// scheme and still load.
  let offline = false;
  win.webContents.session.webRequest.onBeforeRequest({ urls: ['http://*/*', 'https://*/*'] }, (_details, callback) => callback({ cancel: offline }));
  for (const shot of shots) {
    try {
      if (shot.offline !== undefined) offline = shot.offline;
      if (shot.reload) {
        win.webContents.reload();
        await sleep(2000);
      }
      const theme = shot.theme ?? 'dark';
      await win.webContents.executeJavaScript(
        `window.__amSetTheme && window.__amSetTheme(${JSON.stringify(theme)}); window.location.hash = ${JSON.stringify(shot.hash)}; void 0;`,
      );
      await sleep(shot.wait ?? 1400);
      if (shot.scrollTo) {
        await win.webContents.executeJavaScript(
          `(() => { const el = document.querySelector(${JSON.stringify(shot.scrollTo)}); if (el) el.scrollIntoView({ block: 'start' }); })(); void 0;`,
        );
        await sleep(700);
      }
      if (shot.js) {
        // Snippets may use `await`; they run inside an async function that we wait for.
        await win.webContents.executeJavaScript(`(async () => { ${shot.js}; })()`);
        await sleep(900);
      }
      const image = await win.webContents.capturePage();
      const size = image.getSize();
      const resized = size.width > 1600 ? image.resize({ width: Math.round(size.width / 2), quality: 'best' }) : image;
      fs.writeFileSync(path.join(outDir, `${shot.name}.png`), resized.toPNG());
      const crashed = await win.webContents.executeJavaScript(`document.body.innerText.includes('hit a snag') || document.body.innerText.includes('Lost in latent space')`);
      console.log(`captured ${shot.name}${crashed ? '  [CRASH OR NOT FOUND]' : ''}`);
    } catch (err) {
      console.error(`failed ${shot.name}:`, err);
    }
  }
  app.quit();
}
