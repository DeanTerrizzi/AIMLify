import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter } from 'react-router-dom';
import '@fontsource-variable/inter';
import '@fontsource-variable/space-grotesk';
import '@fontsource-variable/jetbrains-mono';
import 'katex/dist/katex.min.css';
import './styles/index.css';
import { restoreNativeStorage } from './lib/native';

async function boot() {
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
}

void boot();
