import { app, BrowserWindow, net } from 'electron';
import { autoUpdater } from 'electron-updater';

const OWNER = 'DeanTerrizzi';
const REPO = 'AIMLify';

export type UpdateStatus =
  | { state: 'idle' }
  | { state: 'dev' }
  | { state: 'checking'; manual: boolean }
  | { state: 'none'; version: string; manual: boolean }
  | { state: 'available'; version: string; url: string; notes?: string; manual: boolean; canAutoInstall: boolean }
  | { state: 'downloading'; version: string; percent: number }
  | { state: 'downloaded'; version: string }
  | { state: 'error'; message: string; manual: boolean };

let lastStatus: UpdateStatus = { state: 'idle' };
let autoUpdaterReady = false;

function broadcast(status: UpdateStatus) {
  lastStatus = status;
  for (const win of BrowserWindow.getAllWindows()) {
    win.webContents.send('update:status', status);
  }
}

/** Compare dotted versions: is `a` newer than `b`? */
export function isNewer(a: string, b: string): boolean {
  const pa = a.split(/[.-]/).map((x) => parseInt(x, 10) || 0);
  const pb = b.split(/[.-]/).map((x) => parseInt(x, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (d !== 0) return d > 0;
  }
  return false;
}

function setupAutoUpdater() {
  if (autoUpdaterReady) return;
  autoUpdaterReady = true;
  autoUpdater.autoDownload = true;
  autoUpdater.autoInstallOnAppQuit = true;
  autoUpdater.on('download-progress', (p) => {
    const version = lastStatus.state === 'available' ? lastStatus.version : '';
    broadcast({ state: 'downloading', version, percent: Math.round(p.percent) });
  });
  autoUpdater.on('update-downloaded', (info) => broadcast({ state: 'downloaded', version: info.version }));
  autoUpdater.on('error', () => {
    /* fall back to the manual download link already shown */
  });
}

/**
 * Checks GitHub Releases for a newer version.
 * - Windows: also downloads it in the background via electron-updater (NSIS supports silent updates).
 * - macOS: unsigned apps cannot self-update, so we surface a download link to the release page instead.
 * - Linux: the AppImage gets the same download link.
 */
export async function checkForUpdates(manual: boolean): Promise<UpdateStatus> {
  if (!app.isPackaged) {
    broadcast({ state: 'dev' });
    return lastStatus;
  }
  broadcast({ state: 'checking', manual });
  try {
    const res = await net.fetch(`https://api.github.com/repos/${OWNER}/${REPO}/releases/latest`, {
      headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'AIMLify-App' },
    });
    if (res.status === 404) {
      broadcast({ state: 'none', version: app.getVersion(), manual });
      return lastStatus;
    }
    if (!res.ok) throw new Error(`GitHub responded with ${res.status}`);
    const release = (await res.json()) as { tag_name?: string; html_url?: string; body?: string };
    const latest = String(release.tag_name ?? '').replace(/^v/, '');
    if (latest && isNewer(latest, app.getVersion())) {
      const canAutoInstall = process.platform === 'win32';
      broadcast({
        state: 'available',
        version: latest,
        url: release.html_url ?? `https://github.com/${OWNER}/${REPO}/releases/latest`,
        notes: release.body?.slice(0, 4000),
        manual,
        canAutoInstall,
      });
      if (canAutoInstall) {
        setupAutoUpdater();
        autoUpdater.checkForUpdates().catch(() => undefined);
      }
    } else {
      broadcast({ state: 'none', version: app.getVersion(), manual });
    }
  } catch (err) {
    broadcast({ state: 'error', message: err instanceof Error ? err.message : String(err), manual });
  }
  return lastStatus;
}

export function installUpdate() {
  if (process.platform === 'win32' && lastStatus.state === 'downloaded') {
    autoUpdater.quitAndInstall();
    return true;
  }
  return false;
}
