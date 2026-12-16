import type { CalibrateIn, CalibrateOut, LiftIn, LiftOut, RemoveIn, RemoveOut } from './algo.worker';
import type { RgbaImage, RoomModel, DepthCalibration, FloatImage, Intrinsics } from '../core/types';
import type { ScanFrame } from '../geometry';

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, { res: (v: any) => void; rej: (e: Error) => void }>();

function w(): Worker {
  if (!worker) {
    worker = new Worker(new URL('./algo.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      const p = pending.get(e.data.id);
      if (!p) return;
      pending.delete(e.data.id);
      if (e.data.error) p.rej(new Error(e.data.error));
      else p.res(e.data.result);
    };
    worker.onerror = (e) => {
      for (const p of pending.values()) p.rej(new Error(e.message || 'Processing worker crashed'));
      pending.clear();
      worker = null;
    };
  }
  return worker;
}

function call<T>(op: string, args: unknown): Promise<T> {
  return new Promise<T>((res, rej) => {
    const id = ++seq;
    pending.set(id, { res, rej });
    w().postMessage({ id, op, args });
  });
}

export const algo = {
  calibrate: (a: CalibrateIn) => call<CalibrateOut>('calibrate', a),
  lift: (a: LiftIn) => call<LiftOut>('lift', a),
  remove: (a: RemoveIn) => call<RemoveOut>('remove', a),
  frameQuality: (img: RgbaImage) => call<{ sharpness: number; signature: Float32Array; over: number; under: number }>('frameQuality', img),
  selectKeyframes: (frames: { sharpness: number; signature: Float32Array; time: number }[], count: number) => call<number[]>('selectKeyframes', { frames, count }),
  fuse: (frames: ScanFrame[], opts?: { cameraHeight?: number; ceilingHeight?: number; maxPoints?: number }) =>
    call<Omit<RoomModel, 'id' | 'name' | 'createdAt'> & { calibrations: Record<string, DepthCalibration> }>('fuse', { frames, opts }),
  measure: (p0: [number, number], p1: [number, number], metric: FloatImage, intrinsics: Intrinsics) => call<number>('measure', { p0, p1, metric, intrinsics }),
};
