import { useEffect, useState } from 'preact/hooks';
import type { Scene, Artifact, RoomModel } from '../core/types';
import type { UnitSystem } from '../core/units';
import { db, loadArtifacts, loadRooms, loadScenes, requestPersistence } from './db';

export type Route =
  | { name: 'home'; tab?: 'scenes' | 'library' | 'rooms' }
  | { name: 'capture'; mode: 'scene' | 'item' | 'room' }
  | { name: 'scene'; id: string }
  | { name: 'import-item'; source: Blob; kind: 'video' | 'photo'; upCam?: [number, number, number] }
  | { name: 'room'; id: string }
  | { name: 'device' };

export interface Busy { label: string; progress?: number }

export interface AppState {
  ready: boolean;
  route: Route;
  scenes: Scene[];
  artifacts: Artifact[];
  rooms: RoomModel[];
  units: UnitSystem;
  hqMatte: boolean;
  busy: Busy | null;
  toast: { text: string; kind: 'info' | 'error' } | null;
}

let state: AppState = {
  ready: false,
  route: { name: 'home' },
  scenes: [],
  artifacts: [],
  rooms: [],
  units: (localStorage.getItem('units') as UnitSystem) || (navigator.language === 'en-US' ? 'imperial' : 'metric'),
  hqMatte: localStorage.getItem('hqMatte') === '1',
  busy: null,
  toast: null,
};
const subs = new Set<() => void>();

export const getState = () => state;
export function setState(patch: Partial<AppState>) {
  state = { ...state, ...patch };
  subs.forEach((f) => f());
}
export function useApp(): AppState {
  const [, force] = useState(0);
  useEffect(() => {
    const f = () => force((n) => n + 1);
    subs.add(f);
    return () => void subs.delete(f);
  }, []);
  return state;
}

export const go = (route: Route) => setState({ route });
export const setBusy = (label: string | null, progress?: number) => setState({ busy: label ? { label, progress } : null });

let toastTimer = 0;
export function toast(text: string, kind: 'info' | 'error' = 'info') {
  setState({ toast: { text, kind } });
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => setState({ toast: null }), kind === 'error' ? 6000 : 2600);
}

/** Runs a long task with the busy overlay; surfaces failures as a toast. */
export async function withBusy<T>(label: string, fn: () => Promise<T>): Promise<T | undefined> {
  setBusy(label);
  try {
    return await fn();
  } catch (e) {
    console.error(e);
    toast(e instanceof Error ? e.message : String(e), 'error');
    return undefined;
  } finally {
    setBusy(null);
  }
}

export async function init() {
  try {
    const [scenes, artifacts, rooms] = await Promise.all([loadScenes(), loadArtifacts(), loadRooms()]);
    const byNew = <T extends { createdAt: number }>(a: T[]) => a.sort((x, y) => y.createdAt - x.createdAt);
    setState({ ready: true, scenes: byNew(scenes), artifacts: byNew(artifacts), rooms: byNew(rooms) });
  } catch (e) {
    console.error(e);
    setState({ ready: true });
    toast('Could not open local storage — changes will not be saved.', 'error');
  }
  void requestPersistence();
}

export function setUnits(units: UnitSystem) {
  localStorage.setItem('units', units);
  setState({ units });
}
export function setHqMatte(on: boolean) {
  localStorage.setItem('hqMatte', on ? '1' : '0');
  setState({ hqMatte: on });
}

async function persist(store: 'scenes' | 'artifacts' | 'rooms', id: string, value: unknown) {
  try {
    await db.put(store, id, value);
  } catch (e) {
    console.error(e);
    toast('Saving failed — storage may be full.', 'error');
  }
}

export function saveScene(scene: Scene) {
  scene.updatedAt = Date.now();
  const scenes = state.scenes.filter((s) => s.id !== scene.id);
  setState({ scenes: [scene, ...scenes].sort((a, b) => b.createdAt - a.createdAt) });
  return persist('scenes', scene.id, scene);
}
export function deleteScene(id: string) {
  setState({ scenes: state.scenes.filter((s) => s.id !== id) });
  return db.del('scenes', id);
}
export function saveArtifact(a: Artifact) {
  setState({ artifacts: [a, ...state.artifacts.filter((x) => x.id !== a.id)] });
  return persist('artifacts', a.id, a);
}
export function deleteArtifact(id: string) {
  setState({ artifacts: state.artifacts.filter((a) => a.id !== id) });
  return db.del('artifacts', id);
}
export function saveRoom(r: RoomModel) {
  setState({ rooms: [r, ...state.rooms.filter((x) => x.id !== r.id)] });
  return persist('rooms', r.id, r);
}
export function deleteRoom(id: string) {
  setState({ rooms: state.rooms.filter((r) => r.id !== id) });
  return db.del('rooms', id);
}

/** Object URL for a blob that lives as long as the blob is referenced by a component. */
export function useBlobUrl(blob: Blob | undefined | null): string | undefined {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!blob) return setUrl(undefined);
    const u = URL.createObjectURL(blob);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [blob]);
  return url;
}
