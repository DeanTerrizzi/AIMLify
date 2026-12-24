import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  Menu,
  net,
  protocol,
  screen,
  shell,
  type MenuItemConstructorOptions,
} from 'electron';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { checkForUpdates, installUpdate } from './updater';
import { runScreenshotTour } from './screenshots';

const DEV_URL = process.env.VITE_DEV_SERVER_URL;
const SCREENSHOT_DIR = process.env.AIML_SCREENSHOT_DIR;
/** Screenshot tours can emulate a phone or tablet viewport, e.g. AIML_VIEWPORT=390x844. */
const VIEWPORT = (() => {
  const m = /^(\d+)x(\d+)$/.exec(process.env.AIML_VIEWPORT ?? '');
  return SCREENSHOT_DIR && m ? { width: Number(m[1]), height: Number(m[2]) } : null;
})();
const SCHEME = 'app';
const HOST = 'aimlify';
export const REPO_URL = 'https://github.com/DeanTerrizzi/AIMLify';

// Screenshot runs use a throwaway profile so they never touch real progress.
if (SCREENSHOT_DIR) {
  app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'aimlify-shots-')));
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: SCHEME,
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
      stream: true,
      codeCache: true,
    },
  },
]);

const rendererDir = path.join(__dirname, '..', 'dist');

// No code comes from the internet: the Python runtime ships with the app. The CDN is only for downloading extra
// Python packages, which are checked against the checksums in Pyodide's lock file.
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "font-src 'self' data:",
  "connect-src 'self' https://cdn.jsdelivr.net https://api.github.com",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'self'",
].join('; ');

function registerAppProtocol() {
  protocol.handle(SCHEME, async (request) => {
    const url = new URL(request.url);
    let pathname = decodeURIComponent(url.pathname);
    if (pathname === '/' || pathname === '') pathname = '/index.html';
    const filePath = path.normalize(path.join(rendererDir, pathname));
    const rel = path.relative(rendererDir, filePath);
    if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
      return new Response('Forbidden', { status: 403 });
    }
    try {
      const response = await net.fetch(pathToFileURL(filePath).toString());
      if (filePath.endsWith('.html')) {
        const headers = new Headers(response.headers);
        headers.set('Content-Security-Policy', CSP);
        headers.set('Content-Type', 'text/html; charset=utf-8');
        return new Response(response.body, { status: response.status, headers });
      }
      return response;
    } catch {
      return new Response('Not found', { status: 404 });
    }
  });
}

/* ----------------------------- Persistent store ----------------------------- */

const dataDir = () => path.join(app.getPath('userData'), 'data');
const safeKey = (key: string) => key.replace(/[^a-zA-Z0-9_.-]/g, '_');
const storeFile = (key: string) => path.join(dataDir(), `${safeKey(key)}.json`);

function readStore(key: string): string | null {
  const file = storeFile(key);
  for (const candidate of [file, `${file}.bak`]) {
    try {
      if (fs.existsSync(candidate)) {
        const text = fs.readFileSync(candidate, 'utf8');
        JSON.parse(text); // validate
        return text;
      }
    } catch {
      /* try the backup */
    }
  }
  return null;
}

function writeStore(key: string, value: string) {
  fs.mkdirSync(dataDir(), { recursive: true });
  const file = storeFile(key);
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, value, 'utf8');
  if (fs.existsSync(file)) {
    try {
      fs.copyFileSync(file, `${file}.bak`);
    } catch {
      /* best effort */
    }
  }
  fs.renameSync(tmp, file);
}

function registerIpc() {
  ipcMain.on('store:get', (event, key: string) => {
    event.returnValue = readStore(String(key));
  });
  ipcMain.handle('store:set', (_event, key: string, value: string) => {
    writeStore(String(key), String(value));
    return true;
  });
  ipcMain.on('store:setSync', (event, key: string, value: string) => {
    try {
      writeStore(String(key), String(value));
      event.returnValue = true;
    } catch {
      event.returnValue = false;
    }
  });
  ipcMain.handle('store:remove', (_event, key: string) => {
    for (const f of [storeFile(String(key)), `${storeFile(String(key))}.bak`]) {
      try {
        fs.unlinkSync(f);
      } catch {
        /* ignore */
      }
    }
    return true;
  });
  ipcMain.on('app:info', (event) => {
    event.returnValue = {
      version: app.getVersion(),
      platform: process.platform,
      arch: process.arch,
      electron: process.versions.electron,
      chrome: process.versions.chrome,
      isPackaged: app.isPackaged,
      isScreenshot: Boolean(SCREENSHOT_DIR),
      freshProfile: process.env.AIML_FRESH === '1',
      repoUrl: REPO_URL,
      dataPath: dataDir(),
    };
  });
  ipcMain.handle('shell:openExternal', (_event, url: string) => {
    if (typeof url === 'string' && /^https?:\/\//i.test(url)) return shell.openExternal(url);
    return undefined;
  });
  ipcMain.handle('shell:showData', () => shell.openPath(dataDir()));
  ipcMain.handle('project:export', (event, folderName: unknown, files: unknown) => exportProjectFolder(event.sender, folderName, files));
  ipcMain.handle('update:check', () => checkForUpdates(true));
  ipcMain.handle('update:install', () => installUpdate());
}

/* ------------------------------ Project export ------------------------------ */

/**
 * Write an exported portfolio project into a new folder the learner chooses. Paths come from the
 * renderer, so every one is normalised and must stay inside the new folder; values starting with
 * "b64:" are binary.
 */
async function exportProjectFolder(sender: Electron.WebContents, folderName: unknown, files: unknown): Promise<{ ok: boolean; canceled?: boolean; path?: string; error?: string }> {
  if (typeof folderName !== 'string' || !files || typeof files !== 'object') return { ok: false, error: 'Nothing to export.' };
  const entries = Object.entries(files as Record<string, unknown>).filter((e): e is [string, string] => typeof e[1] === 'string');
  const totalBytes = entries.reduce((n, [, v]) => n + v.length, 0);
  if (!entries.length || entries.length > 2000 || totalBytes > 60_000_000) return { ok: false, error: 'The project is too large to export.' };
  const win = BrowserWindow.fromWebContents(sender);
  const options: Electron.OpenDialogOptions = { title: 'Choose where to save your project', buttonLabel: 'Save here', properties: ['openDirectory', 'createDirectory'] };
  const choice = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options);
  if (choice.canceled || !choice.filePaths[0]) return { ok: false, canceled: true };
  const base = folderName.replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^[-.]+|[-.]+$/g, '').slice(0, 60) || 'project';
  let target = path.join(choice.filePaths[0], base);
  for (let n = 2; fs.existsSync(target); n++) target = path.join(choice.filePaths[0], `${base}-${n}`);
  try {
    for (const [rel, value] of entries) {
      const full = path.resolve(target, path.normalize(rel).replace(/^([/\\])+/, ''));
      if (!full.startsWith(target + path.sep)) continue;
      fs.mkdirSync(path.dirname(full), { recursive: true });
      if (value.startsWith('b64:')) fs.writeFileSync(full, Buffer.from(value.slice(4), 'base64'));
      else fs.writeFileSync(full, value, 'utf8');
    }
  } catch (err) {
    return { ok: false, error: `Could not write the project: ${(err as Error).message}` };
  }
  void shell.openPath(target);
  return { ok: true, path: target };
}

/* ------------------------------- Window state ------------------------------- */

interface WindowState {
  x?: number;
  y?: number;
  width: number;
  height: number;
  maximized?: boolean;
}

const windowStateFile = () => path.join(app.getPath('userData'), 'window-state.json');

function loadWindowState(): WindowState {
  const fallback: WindowState = { width: 1380, height: 880 };
  if (SCREENSHOT_DIR) return VIEWPORT ?? { width: 1440, height: 900 };
  try {
    const s = JSON.parse(fs.readFileSync(windowStateFile(), 'utf8')) as WindowState;
    if (typeof s.width !== 'number' || typeof s.height !== 'number') return fallback;
    if (typeof s.x === 'number' && typeof s.y === 'number') {
      const visible = screen.getAllDisplays().some((d) => {
        const b = d.workArea;
        return s.x! >= b.x - 40 && s.y! >= b.y - 40 && s.x! < b.x + b.width - 80 && s.y! < b.y + b.height - 80;
      });
      if (!visible) {
        delete s.x;
        delete s.y;
      }
    }
    return s;
  } catch {
    return fallback;
  }
}

function saveWindowState(win: BrowserWindow) {
  if (SCREENSHOT_DIR) return;
  try {
    const bounds = win.getNormalBounds();
    const state: WindowState = { ...bounds, maximized: win.isMaximized() };
    fs.writeFileSync(windowStateFile(), JSON.stringify(state));
  } catch {
    /* ignore */
  }
}

/* --------------------------------- Window ---------------------------------- */

let mainWindow: BrowserWindow | null = null;

function isAppUrl(url: string) {
  if (DEV_URL) return url.startsWith(DEV_URL);
  return url.startsWith(`${SCHEME}://${HOST}`);
}

function createWindow() {
  const state = loadWindowState();
  const isMac = process.platform === 'darwin';

  const win = new BrowserWindow({
    x: state.x,
    y: state.y,
    width: state.width,
    height: state.height,
    minWidth: VIEWPORT ? VIEWPORT.width : 1024,
    minHeight: VIEWPORT ? VIEWPORT.height : 680,
    show: false,
    title: 'AIMLify',
    backgroundColor: '#070b1a',
    titleBarStyle: isMac ? 'hiddenInset' : 'default',
    trafficLightPosition: isMac ? { x: 18, y: 20 } : undefined,
    autoHideMenuBar: !isMac,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  mainWindow = win;

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) {
      event.preventDefault();
      if (/^https?:\/\//i.test(url)) void shell.openExternal(url);
    }
  });

  win.once('ready-to-show', () => {
    if (state.maximized) win.maximize();
    win.show();
  });
  win.on('close', () => saveWindowState(win));
  win.on('closed', () => {
    mainWindow = null;
  });

  if (DEV_URL) void win.loadURL(DEV_URL);
  else void win.loadURL(`${SCHEME}://${HOST}/index.html`);

  if (SCREENSHOT_DIR) {
    win.webContents.once('did-finish-load', () => {
      void runScreenshotTour(win, SCREENSHOT_DIR);
    });
  } else if (app.isPackaged) {
    // Quietly look for a new release a few seconds after launch.
    win.webContents.once('did-finish-load', () => {
      setTimeout(() => void checkForUpdates(false), 4000);
    });
  }

  buildMenu(win);
  return win;
}

function buildMenu(win: BrowserWindow) {
  const isMac = process.platform === 'darwin';
  const nav = (route: string) => () => win.webContents.send('app:navigate', route);
  const command = (name: string) => () => win.webContents.send('app:command', name);

  const template: MenuItemConstructorOptions[] = [
    ...(isMac
      ? ([
          {
            label: app.name,
            submenu: [
              { role: 'about' },
              { label: 'Check for Updates…', click: () => void checkForUpdates(true) },
              { type: 'separator' },
              { label: 'Settings…', accelerator: 'Cmd+,', click: nav('/settings') },
              { type: 'separator' },
              { role: 'services' },
              { type: 'separator' },
              { role: 'hide' },
              { role: 'hideOthers' },
              { role: 'unhide' },
              { type: 'separator' },
              { role: 'quit' },
            ],
          },
        ] as MenuItemConstructorOptions[])
      : []),
    {
      label: 'File',
      submenu: [
        ...(isMac
          ? []
          : ([
              { label: 'Settings', accelerator: 'Ctrl+,', click: nav('/settings') },
              { type: 'separator' },
            ] as MenuItemConstructorOptions[])),
        isMac ? { role: 'close' } : { role: 'quit' },
      ],
    },
    { role: 'editMenu' },
    {
      label: 'Go',
      submenu: [
        { label: 'Home', accelerator: 'CmdOrCtrl+1', click: nav('/') },
        { label: 'Learn', accelerator: 'CmdOrCtrl+2', click: nav('/learn') },
        { label: 'Practice Arena', accelerator: 'CmdOrCtrl+3', click: nav('/practice') },
        { label: 'Labs', accelerator: 'CmdOrCtrl+4', click: nav('/labs') },
        { label: 'Interview Prep', accelerator: 'CmdOrCtrl+5', click: nav('/interview') },
        { label: 'Flashcards', accelerator: 'CmdOrCtrl+6', click: nav('/flashcards') },
        { label: 'Profile', accelerator: 'CmdOrCtrl+7', click: nav('/profile') },
        { type: 'separator' },
        { label: 'Search…', accelerator: 'CmdOrCtrl+K', click: command('search') },
      ],
    },
    { role: 'viewMenu' },
    { role: 'windowMenu' },
    {
      role: 'help',
      submenu: [
        { label: "What's New", click: nav('/whats-new') },
        { label: 'AIMLify on GitHub', click: () => void shell.openExternal(REPO_URL) },
        { label: 'Report an Issue', click: () => void shell.openExternal(`${REPO_URL}/issues`) },
        ...(isMac
          ? []
          : ([
              { type: 'separator' },
              { label: 'Check for Updates…', click: () => void checkForUpdates(true) },
            ] as MenuItemConstructorOptions[])),
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

/* -------------------------------- Lifecycle -------------------------------- */

const gotLock = SCREENSHOT_DIR ? true : app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.setAboutPanelOptions?.({
    applicationName: 'AIMLify',
    applicationVersion: app.getVersion(),
    credits: 'Learn AI and machine learning from first principles to the research frontier.',
    website: REPO_URL,
  });

  void app.whenReady().then(() => {
    registerAppProtocol();
    registerIpc();
    createWindow();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createWindow();
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin' || SCREENSHOT_DIR) app.quit();
  });
}
