/**
 * Vite plugin for the browser version: `npm run build:web` (vite build --mode web) writes the site to dist-web/.
 * On top of the ordinary build it adds
 *
 *   sw.js                 web/sw.js plus the list of this release's files, for offline use and updates
 *   manifest.webmanifest  so browsers can install AIMLify like an app
 *   icons/, social.png    from web/
 *
 * and, in index.html, the page description, a content security policy (GitHub Pages can't send one as a header) and a
 * loading screen for the first visit. The desktop and phone apps don't contain any of this.
 */
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';

const root = import.meta.dirname;
const SITE = 'https://deanterrizzi.github.io/AIMLify/';
const TITLE = 'AIMLify: learn AI and machine learning';
const DESCRIPTION =
  'Learn AI and machine learning from first principles to research level: interactive lessons, hands-on labs, Python exercises that run in your browser, portfolio projects and interview practice. Free and open source.';

// The same policy as the desktop app (electron/main.ts). Updates come from the site itself, so GitHub isn't needed.
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "font-src 'self' data:",
  "connect-src 'self' https://cdn.jsdelivr.net",
  "worker-src 'self' blob:",
  "manifest-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'none'",
].join('; ');

const HEAD = `<meta http-equiv="Content-Security-Policy" content="${CSP}" />
    <title>${TITLE}</title>
    <meta name="description" content="${DESCRIPTION}" />
    <meta property="og:type" content="website" />
    <meta property="og:title" content="${TITLE}" />
    <meta property="og:description" content="${DESCRIPTION}" />
    <meta property="og:url" content="${SITE}" />
    <meta property="og:image" content="${SITE}social.png" />
    <meta name="twitter:card" content="summary_large_image" />
    <link rel="canonical" href="${SITE}" />
    <link rel="manifest" href="./manifest.webmanifest" />
    <link rel="icon" type="image/png" href="./icons/favicon.png" />
    <link rel="apple-touch-icon" href="./icons/apple-touch-icon.png" />
    <style>
      html { background: #070b1a; }
      #splash { position: fixed; inset: 0; display: grid; place-content: center; justify-items: center; gap: 18px; color: #aab4d6; font: 600 15px system-ui, sans-serif; }
      #splash img { width: 96px; height: 96px; }
      #root:not(:empty) + #splash { display: none; }
    </style>`;

const BODY = `<div id="root"></div>
    <div id="splash"><img src="./icons/icon-192.png" alt="" /><span>Loading AIMLify…</span></div>
    <noscript>AIMLify needs JavaScript to run. You can also get it as an app for Mac, Windows, Linux and Android: https://github.com/DeanTerrizzi/AIMLify/releases</noscript>`;

const MANIFEST = {
  name: 'AIMLify',
  short_name: 'AIMLify',
  description: DESCRIPTION,
  lang: 'en',
  start_url: './',
  scope: './',
  display: 'standalone',
  background_color: '#070b1a',
  theme_color: '#070b1a',
  categories: ['education'],
  icons: [
    { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
    { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png' },
    { src: 'icons/maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
  ],
  shortcuts: [
    { name: 'Practice', url: './#/practice' },
    { name: 'Flashcards', url: './#/flashcards' },
  ],
};

/** Files nobody needs offline: older font formats, link previews, install icons and licence texts. */
const ONLINE_ONLY = /\.(ttf|woff)$|^(sw\.js|social\.png|python\/LICENSES\.txt|icons\/(icon-512|maskable-512|apple-touch-icon)\.png)$/;
/** Files with the same name in every release. The others have a hash in their name. */
const FIXED_NAME = /^(?!assets\/)/;
/** The app's typefaces and the ones for formulas. (Safari can load fonts without asking the service worker, so they can't be left until they're used.) */
const FONTS = /\/((inter|space-grotesk|jetbrains-mono)-latin-wght-normal|KaTeX_)[^/]*\.woff2$/;

function filesIn(dir: string, prefix = ''): string[] {
  return readdirSync(path.join(dir, prefix), { withFileTypes: true }).flatMap((e) => {
    const rel = prefix ? `${prefix}/${e.name}` : e.name;
    return e.isDirectory() ? filesIn(dir, rel) : [rel];
  });
}

interface Chunk {
  type: 'chunk' | 'asset';
  fileName: string;
  isEntry?: boolean;
  facadeModuleId?: string | null;
  imports?: string[];
  dynamicImports?: string[];
  viteMetadata?: { importedCss?: Set<string> };
}

/** Loaded when the learner opens that lesson, lab or project, so not part of the shell. */
const ON_DEMAND = /\/src\/(content|widgets\/labs)\//;

/** What the app needs to start and to move between pages: the entry, every page, and whatever those share. */
function shellOf(bundle: Record<string, Chunk>): Set<string> {
  const shell = new Set<string>();
  const add = (file: string) => {
    const chunk = bundle[file];
    if (!chunk || shell.has(file)) return;
    shell.add(file);
    chunk.viteMetadata?.importedCss?.forEach((css) => shell.add(css));
    chunk.imports?.forEach(add);
    for (const f of chunk.dynamicImports ?? []) if (!ON_DEMAND.test(bundle[f]?.facadeModuleId ?? '')) add(f);
  };
  for (const c of Object.values(bundle)) if (c.type === 'chunk' && c.isEntry) add(c.fileName);
  return shell;
}

export function webPlugin(version: string): Plugin {
  let outDir = '';
  return {
    name: 'aimlify-web',
    apply: (_config, env) => env.command === 'build' && env.mode === 'web',
    enforce: 'post',
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    transformIndexHtml: {
      order: 'post',
      handler: (html) => {
        const out = html.replace(/<title>.*?<\/title>/, HEAD).replace('<div id="root"></div>', BODY);
        if (!out.includes('Content-Security-Policy') || !out.includes('id="splash"')) throw new Error('index.html changed: update web-plugin.mts');
        return out;
      },
    },
    writeBundle(_options, bundle) {
      writeFileSync(path.join(outDir, 'manifest.webmanifest'), JSON.stringify(MANIFEST, null, 2));
      for (const file of filesIn(path.join(root, 'web'))) {
        if (file === 'sw.js') continue;
        mkdirSync(path.dirname(path.join(outDir, file)), { recursive: true });
        copyFileSync(path.join(root, 'web', file), path.join(outDir, file));
      }
      const files: Record<string, [number, string | 0]> = {};
      const shell = shellOf(bundle as unknown as Record<string, Chunk>);
      for (const file of filesIn(outDir).sort()) {
        if (ONLINE_ONLY.test(file)) continue;
        const fixed = FIXED_NAME.test(file);
        files[file] = [statSync(path.join(outDir, file)).size, fixed ? createHash('sha256').update(readFileSync(path.join(outDir, file))).digest('base64') : 0];
        if ((fixed && !file.startsWith('python/')) || FONTS.test(file)) shell.add(file);
      }
      const build = { version, files, shell: [...shell].filter((f) => f in files).sort() };
      writeFileSync(path.join(outDir, 'sw.js'), `const BUILD = ${JSON.stringify(build)};\n${readFileSync(path.join(root, 'web/sw.js'), 'utf8')}`);
      const total = Object.values(files).reduce((n, [bytes]) => n + bytes, 0);
      const start = build.shell.reduce((n, f) => n + files[f][0], 0);
      console.log(`web: ${Object.keys(files).length} files, ${(total / 1e6).toFixed(1)} MB; ${build.shell.length} of them (${(start / 1e6).toFixed(1)} MB) saved on the first visit`);
    },
  };
}
