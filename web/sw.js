/*
 * Service worker for the browser version: keeps AIMLify's files in the browser, so it opens and works without a
 * connection. web-plugin.mts puts a line in front of this file when it builds the site:
 *
 *   const BUILD = { version, files: { path: [bytes, sha256 or 0] }, shell: [paths] };
 *
 * `shell` is what the app needs to start, saved when the worker is installed. Everything else is saved the first
 * time it's used, or all at once from Settings. A path with a checksum keeps its name between releases (index.html,
 * the Python files); the others have a hash in their name and never change.
 *
 * Every release has the same cache. Entries are keyed by content, so an update downloads only what changed, and the
 * old release keeps working until the new one takes over and removes what it no longer needs.
 */
/* global BUILD */
const CACHE = 'aimlify-files';
const SCOPE = new URL(self.registration.scope);
/** Present when the learner asked to keep everything, so that an update brings all of its files too. */
const KEEP_ALL = new URL('__keep-all', SCOPE).href;

const checksum = (path) => BUILD.files[path][1];
/** The page itself is requested as the folder's address, like the browser does. */
const addressOf = (path) => new URL(path === 'index.html' ? './' : path, SCOPE).href;
const keyOf = (path) => (checksum(path) ? `${new URL(path, SCOPE).href}?${checksum(path).slice(0, 16)}` : addressOf(path));

/** Files with a fixed name are checked, so a page never mixes files from two releases. */
async function download(path) {
  const sum = checksum(path);
  const response = await fetch(addressOf(path), sum ? { cache: 'no-cache', integrity: `sha256-${sum}` } : undefined);
  if (!response.ok) throw new TypeError(`${path}: HTTP ${response.status}`);
  return response;
}

async function keep(cache, path) {
  if (await cache.match(keyOf(path))) return;
  await cache.put(keyOf(path), await download(path));
}

/** Save several files, a few at a time. */
async function keepEach(cache, paths) {
  const queue = [...paths];
  const next = async () => {
    for (let path = queue.shift(); path !== undefined; path = queue.shift()) await keep(cache, path);
  };
  await Promise.all(Array.from({ length: 6 }, next));
}

async function saved(cache) {
  const keys = new Set((await cache.keys()).map((request) => request.url));
  return Object.keys(BUILD.files).filter((path) => keys.has(keyOf(path)));
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE).then(async (cache) => {
      await keepEach(cache, BUILD.shell);
      if (await cache.match(KEEP_ALL)) await keepEach(cache, Object.keys(BUILD.files));
    }),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.open(CACHE).then(async (cache) => {
      const wanted = new Set([KEEP_ALL, ...Object.keys(BUILD.files).map(keyOf)]);
      for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
      await self.clients.claim();
    }),
  );
});

async function serve(event, path) {
  let cache;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(keyOf(path));
    if (hit) return hit;
  } catch {
    /* no storage, as in some private windows: use the network */
  }
  const response = await download(path);
  if (cache) event.waitUntil(cache.put(keyOf(path), response.clone()).catch(() => undefined));
  return response;
}

self.addEventListener('fetch', (event) => {
  const { method, url } = event.request;
  const { origin, pathname } = new URL(url);
  if (method !== 'GET' || origin !== SCOPE.origin || !pathname.startsWith(SCOPE.pathname)) return;
  const path = decodeURIComponent(pathname.slice(SCOPE.pathname.length)) || 'index.html';
  if (Object.hasOwn(BUILD.files, path)) event.respondWith(serve(event, path));
});

/** Requests from the page (src/lib/web.ts). Each one is answered on the port that came with it. */
const answers = {
  version: () => BUILD.version,
  /** Take over from the previous release now, instead of when its last tab closes. */
  activate: () => self.skipWaiting(),
  /** Save files that the page loaded before this worker was in charge. */
  async loaded(cache, { urls }) {
    const paths = urls.filter((u) => u.startsWith(SCOPE.href)).map((u) => decodeURIComponent(new URL(u).pathname.slice(SCOPE.pathname.length)) || 'index.html');
    await keepEach(cache, paths.filter((path) => Object.hasOwn(BUILD.files, path)));
  },
  /** What's saved so far, and what isn't. */
  async status(cache) {
    const have = new Set(await saved(cache));
    const all = Object.entries(BUILD.files).map(([path, [bytes]]) => ({ url: addressOf(path), bytes, saved: have.has(path) }));
    return { keepAll: Boolean(await cache.match(KEEP_ALL)), files: all };
  },
  async keepAll(cache, { on }) {
    if (on) await cache.put(KEEP_ALL, new Response('yes'));
    else await cache.delete(KEEP_ALL);
  },
  /** Free the space taken by everything the app doesn't need to start. */
  async forget(cache) {
    const shell = new Set(BUILD.shell.map(keyOf));
    for (const request of await cache.keys()) if (!shell.has(request.url)) await cache.delete(request);
  },
};

self.addEventListener('message', (event) => {
  const answer = answers[event.data?.type];
  const port = event.ports[0];
  if (!answer || !port) return;
  event.waitUntil(
    caches
      .open(CACHE)
      .then((cache) => answer(cache, event.data))
      .then(
        (value) => port.postMessage({ value }),
        (error) => port.postMessage({ error: String(error) }),
      ),
  );
});
