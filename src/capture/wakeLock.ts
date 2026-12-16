/**
 * Keep the screen awake during capture; no-op when unsupported. The lock is dropped by the browser
 * whenever the page is hidden, so it is re-acquired on visibilitychange until the returned release
 * function is called. Never throws.
 */
export async function keepAwake(): Promise<() => void> {
  const wl: any = typeof navigator !== 'undefined' ? (navigator as any).wakeLock : undefined;
  if (!wl || typeof wl.request !== 'function' || typeof document === 'undefined') return () => {};
  let sentinel: any = null;
  let released = false;
  const acquire = async () => {
    if (released || document.visibilityState !== 'visible') return;
    try {
      const s = await wl.request('screen');
      if (released) { s.release().catch(() => {}); return; }
      sentinel = s;
    } catch { /* low battery / not allowed — ignore */ }
  };
  const onVis = () => { if (document.visibilityState === 'visible') void acquire(); };
  document.addEventListener('visibilitychange', onVis);
  await acquire();
  return () => {
    released = true;
    document.removeEventListener('visibilitychange', onVis);
    try { sentinel?.release?.().catch?.(() => {}); } catch { /* ignore */ }
    sentinel = null;
  };
}
