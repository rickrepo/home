import type { Scene, Artifact, RoomModel } from '../core/types';

const DB = 'restage';
const STORES = ['scenes', 'artifacts', 'rooms', 'kv'] as const;
type StoreName = (typeof STORES)[number];

let dbp: Promise<IDBDatabase> | null = null;
function open(): Promise<IDBDatabase> {
  if (!dbp) {
    dbp = new Promise((res, rej) => {
      const r = indexedDB.open(DB, 1);
      r.onupgradeneeded = () => {
        for (const s of STORES) if (!r.result.objectStoreNames.contains(s)) r.result.createObjectStore(s);
      };
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
  }
  return dbp;
}

function tx<T>(store: StoreName, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return open().then(
    (db) =>
      new Promise<T>((res, rej) => {
        const t = db.transaction(store, mode);
        const rq = fn(t.objectStore(store));
        t.oncomplete = () => res(rq.result);
        t.onerror = () => rej(t.error);
        t.onabort = () => rej(t.error ?? new Error('Storage transaction aborted (device may be out of space)'));
      }),
  );
}

export const db = {
  all: <T,>(store: StoreName) => tx<T[]>(store, 'readonly', (s) => s.getAll()),
  get: <T,>(store: StoreName, id: string) => tx<T | undefined>(store, 'readonly', (s) => s.get(id)),
  put: (store: StoreName, id: string, value: unknown) => tx(store, 'readwrite', (s) => s.put(value, id)),
  del: (store: StoreName, id: string) => tx(store, 'readwrite', (s) => s.delete(id)),
};

export const loadScenes = () => db.all<Scene>('scenes');
export const loadArtifacts = () => db.all<Artifact>('artifacts');
export const loadRooms = () => db.all<RoomModel>('rooms');

/** Ask the browser not to evict our data under storage pressure. */
export async function requestPersistence(): Promise<boolean> {
  try {
    return (await navigator.storage?.persist?.()) ?? false;
  } catch {
    return false;
  }
}

/** Removes everything Restage has stored on this device: scenes, library, rooms, settings and cached models. */
export async function eraseAllData(): Promise<void> {
  try { (await open()).close(); } catch { /* not open */ }
  dbp = null;
  await new Promise<void>((res) => {
    const r = indexedDB.deleteDatabase(DB);
    r.onsuccess = r.onerror = r.onblocked = () => res();
  });
  if ('caches' in self) for (const k of await caches.keys()) await caches.delete(k);
  localStorage.clear();
  sessionStorage.clear();
  for (const reg of (await navigator.serviceWorker?.getRegistrations?.()) ?? []) await reg.unregister();
}
