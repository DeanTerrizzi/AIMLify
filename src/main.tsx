import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter } from 'react-router-dom';
import '@fontsource-variable/inter';
import '@fontsource-variable/space-grotesk';
import '@fontsource-variable/jetbrains-mono';
import 'katex/dist/katex.min.css';
import './styles/index.css';
import { restoreNativeStorage } from './lib/native';
import { isWebVersion, listenToBrowser, startServiceWorker } from './lib/web';

async function boot() {
  if (isWebVersion) listenToBrowser((key) => void reloadStore(key));
  // On iOS and Android, restore saved progress from native storage before the store reads it.
  await restoreNativeStorage();
  const [{ App }, { appInfo }, { seedDemoProfile }] = await Promise.all([import('./App'), import('./lib/platform'), import('./store/demo')]);
  if (appInfo.isScreenshot && !appInfo.freshProfile) seedDemoProfile();
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <HashRouter>
        <App />
      </HashRouter>
    </StrictMode>,
  );
  if (isWebVersion) setTimeout(() => void startServiceWorker(), 1500);
}

/** Browser version: another tab saved something, so read it again before this tab overwrites it with older data. */
async function reloadStore(key: string) {
  const [{ useProgress }, { useWorkspace }] = await Promise.all([import('./store/progress'), import('./store/workspace')]);
  for (const store of [useProgress, useWorkspace]) if (store.persist.getOptions().name === key) await store.persist.rehydrate();
}

void boot();
