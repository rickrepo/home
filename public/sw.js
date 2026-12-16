// App-shell cache so Restage opens offline. Model weights are cached separately by the ML runtime (Cache API).
const CACHE = 'restage-shell-v1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(
  caches.keys().then((keys) => Promise.all(keys.filter((k) => k.startsWith('restage-shell-') && k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()),
));
// Static hosts (e.g. GitHub Pages) cannot send COOP/COEP headers, so add them here: cross-origin isolation
// lets the WASM fallback run multi-threaded on phones without WebGPU.
function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  // network-first for navigations so updates arrive; cache-first for hashed assets
  const isNav = e.request.mode === 'navigate';
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    if (!isNav) {
      const hit = await cache.match(e.request);
      if (hit) return isolate(hit);
    }
    try {
      const res = await fetch(e.request);
      if (res.ok && res.status === 200) cache.put(e.request, res.clone());
      return isolate(res);
    } catch (err) {
      const hit = await cache.match(e.request, { ignoreSearch: isNav });
      if (hit) return isolate(hit);
      throw err;
    }
  })());
});
