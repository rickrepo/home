/**
 * Walk-through scan pipeline (main-thread orchestration):
 *   live:   camera frames → tracker worker (2D feature tracks) + keyframe JPEGs
 *   after:  depth per keyframe (ML worker, GPU) → pose solve (tracker worker) → dense fusion (recon worker)
 */
import type { DepthCalibration, Frame, Intrinsics, RawDepth, RoomModel, Vec3 } from '../core/types';
import type { FuseView, GrayImage, WalkKeyframeInput, WalkModel, WalkSolution } from '../core/walk';
import { uid } from '../core/units';
import { decode, drawToCanvas, fitSize, toRgba } from '../app/img';
import { ml } from '../app/pipeline';

export interface WalkKeyframe {
  image: Blob;
  width: number;
  height: number;
  intrinsics: Intrinsics;
  /** Camera-to-world rotation from the motion sensors at capture time (may be absent). */
  rotation?: number[];
  time: number;
}
export interface WalkRecording { keyframes: WalkKeyframe[]; duration: number; frames: number }
export interface PushStatus { tracked: number; added: number; medianFlow: number; keyframeIndex: number | null; health: number }

async function thumbOf(image: Blob): Promise<string> {
  const bmp = await decode(image);
  const t = fitSize(bmp.width, bmp.height, 200);
  const url = drawToCanvas(bmp, t.width, t.height).toDataURL('image/jpeg', 0.7);
  bmp.close();
  return url;
}

/** Halves a depth map (the pose solver only samples it sparsely, and a full copy per view is costly on a phone). */
function halve(raw: RawDepth): RawDepth {
  const w = raw.width >> 1, h = raw.height >> 1, out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = 2 * y * raw.width + 2 * x;
    out[y * w + x] = 0.25 * (raw.data[i] + raw.data[i + 1] + raw.data[i + raw.width] + raw.data[i + raw.width + 1]);
  }
  return { ...raw, width: w, height: h, data: out };
}

function rpcWorker(make: () => Worker) {
  let w: Worker | null = null;
  let seq = 0;
  const pending = new Map<number, { res: (v: any) => void; rej: (e: Error) => void; onProgress?: (p: number) => void; onNeed?: (i: number, token: number) => void }>();
  const get = () => {
    if (!w) {
      w = make();
      w.onmessage = (e) => {
        const p = pending.get(e.data.id);
        if (!p) return;
        if (e.data.progress != null) return p.onProgress?.(e.data.progress);
        if (e.data.need != null) return p.onNeed?.(e.data.need, e.data.token);
        pending.delete(e.data.id);
        if (e.data.error) p.rej(new Error(e.data.error)); else p.res(e.data.result);
      };
      w.onerror = (e) => { for (const p of pending.values()) p.rej(new Error(e.message || 'Worker crashed (the device may be out of memory)')); pending.clear(); w = null; };
    }
    return w;
  };
  return {
    call<T>(msg: Record<string, unknown>, transfer: Transferable[] = [], hooks: { onProgress?: (p: number) => void; onNeed?: (i: number, token: number) => void } = {}): Promise<T> {
      return new Promise<T>((res, rej) => { const id = ++seq; pending.set(id, { res, rej, ...hooks }); get().postMessage({ ...msg, id }, transfer); });
    },
    send(msg: Record<string, unknown>, transfer: Transferable[] = []) { get().postMessage(msg, transfer); },
    terminate() { w?.terminate(); w = null; pending.clear(); },
  };
}

const trackW = rpcWorker(() => new Worker(new URL('./track.worker.ts', import.meta.url), { type: 'module' }));
const reconW = rpcWorker(() => new Worker(new URL('./recon.worker.ts', import.meta.url), { type: 'module' }));

export const tracker = {
  begin: () => trackW.call<boolean>({ op: 'begin' }),
  push: (gray: GrayImage, isKeyframe: boolean, rotation?: number[], intrinsics?: Intrinsics) =>
    trackW.call<PushStatus>({ op: 'push', gray, isKeyframe, rotation, intrinsics }, [gray.data.buffer as ArrayBuffer]),
  end: () => trackW.call<{ keyframes: number; tracks: number }>({ op: 'end' }),
};

export interface WalkProgress { stage: 'depth' | 'solve' | 'fuse' | 'save'; label: string; progress: number }
export interface WalkResult { room: RoomModel; frames: Frame[]; solution: WalkSolution }

/** Runs everything after the camera stops. `tracker.end()` must already have been called. */
export async function processWalk(rec: WalkRecording, name: string, onProgress: (p: WalkProgress) => void, opts: { cameraHeight?: number } = {}): Promise<WalkResult> {
  const n = rec.keyframes.length;
  if (n < 8) throw new Error('The scan is too short — film for at least 15–20 seconds while walking around the room.');

  // 1. depth for every keyframe
  const raws: RawDepth[] = [];
  for (let i = 0; i < n; i++) {
    onProgress({ stage: 'depth', label: `Understanding depth · view ${i + 1} of ${n}`, progress: (i / n) * 0.45 });
    raws.push(await ml().estimateDepth(await decode(rec.keyframes[i].image)));
  }

  // 2. camera poses + metric depth
  onProgress({ stage: 'solve', label: 'Working out where the camera was', progress: 0.45 });
  const inputs: WalkKeyframeInput[] = rec.keyframes.map((k, i) => ({ intrinsics: k.intrinsics, sensorRotation: k.rotation, raw: halve(raws[i]), time: k.time }));
  const solution = await trackW.call<WalkSolution>({ op: 'solve', keyframes: inputs, cameraHeight: opts.cameraHeight }, [], {
    onProgress: (p) => onProgress({ stage: 'solve', label: 'Working out where the camera was', progress: 0.45 + p * 0.15 }),
  });
  const good = solution.poses.map((p, i) => (p && solution.depth[i] ? i : -1)).filter((i) => i >= 0);
  if (good.length < Math.max(6, n * 0.3)) {
    throw new Error(`Only ${good.length} of ${n} views could be placed. ${solution.stats.warnings[0] ?? 'Try again moving more slowly, keeping some floor and textured surfaces in view.'}`);
  }

  // 3. dense fusion
  const view = async (gi: number): Promise<FuseView> => {
    const i = good[gi], k = rec.keyframes[i];
    const bmp = await decode(k.image);
    const color = toRgba(bmp, bmp.width, bmp.height);
    bmp.close();
    const s = color.width / k.intrinsics.width;
    const intrinsics: Intrinsics = { width: color.width, height: color.height, fx: k.intrinsics.fx * s, fy: k.intrinsics.fy * s, cx: k.intrinsics.cx * s, cy: k.intrinsics.cy * s };
    return { color, intrinsics, raw: raws[i], depth: solution.depth[i]!, pose: solution.poses[i]! };
  };
  await reconW.call({ op: 'begin' });
  for (let gi = 0; gi < good.length; gi++) {
    onProgress({ stage: 'fuse', label: `Building the 3D model · view ${gi + 1} of ${good.length}`, progress: 0.6 + (gi / good.length) * 0.2 });
    const v = await view(gi);
    // raw depth is needed again later, so it is copied (not transferred); the colour buffer is transferred
    await reconW.call({ op: 'add', view: v }, [v.color.data.buffer as ArrayBuffer]);
  }
  const model = await reconW.call<WalkModel>({ op: 'finish' }, [], {
    onProgress: (p) => onProgress({ stage: 'fuse', label: 'Texturing the 3D model', progress: 0.8 + p * 0.18 }),
    onNeed: (gi, token) => void view(gi).then((v) => reconW.send({ op: 'view', token, view: v }, [v.color.data.buffer as ArrayBuffer])),
  });
  reconW.terminate(); // frees the fusion volume

  // 4. package: each registered keyframe doubles as a ready-made design scene (photo + metric depth + pose)
  onProgress({ stage: 'save', label: 'Saving', progress: 0.98 });
  const frames: Frame[] = good.map((i) => {
    const k = rec.keyframes[i], pose = solution.poses[i]!, fit = solution.depth[i]!;
    const R = pose.R;
    const calibration: DepthCalibration = {
      kind: 'relative-disparity', a: fit.a, b: fit.b, upCam: [R[3], R[4], R[5]] as Vec3, cameraHeight: Math.max(0.2, pose.t[1]),
      floorConfidence: solution.stats.confidence, scaleSource: opts.cameraHeight ? 'user-height' : 'assumed-height',
    };
    return { id: uid(), image: k.image, width: k.width, height: k.height, intrinsics: k.intrinsics, sensorUpCam: calibration.upCam, sensorRotation: R, rawDepth: raws[i], calibration, capturedAt: Date.now() };
  });
  const room: RoomModel = {
    id: uid(), name, points: new Float32Array(0), colors: new Uint8Array(0),
    floorPolygon: model.floorPolygon, ceilingHeight: model.ceilingHeight, dimensions: model.dimensions, wallAngle: model.wallAngle,
    frameIds: frames.map((f) => f.id), createdAt: Date.now(),
    model, views: await Promise.all(good.map(async (i, gi) => ({ frameId: frames[gi].id, pose: solution.poses[i]!, thumb: await thumbOf(rec.keyframes[i].image) }))),
    quality: { registered: good.length, total: n, reprojRms: solution.stats.reprojRms, depthRms: solution.stats.depthRms, loopClosures: solution.stats.loopClosures, confidence: solution.stats.confidence, warnings: solution.stats.warnings },
  };
  return { room, frames, solution };
}

/** Free worker memory if the user abandons a scan. */
export function resetWalkWorkers() { trackW.terminate(); reconW.terminate(); }
