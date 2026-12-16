/**
 * Orchestrates capture → depth → calibration → lift / remove. Main thread only does decode/encode;
 * neural nets run in the ML worker (GPU), classical vision in the algo worker (CPU).
 */
import type {
  Artifact, ArtifactView, DepthCalibration, FloatImage, Frame, GrayImage, Intrinsics, Rect, ReferenceMeasurement, Removal, Scene, Vec3,
} from '../core/types';
import { uid } from '../core/units';
import { MlClient, type MlProgress, type SegPoint } from '../ml/client';
import { defaultIntrinsics, pitchFromUp } from '../geometry';
import { algo } from './algo';
import type { LiftOut } from './algo.worker';
import { canvasToBlob, decode, drawToCanvas, fitSize, makeCanvas, meanLight, rgbaToBlob, toRgba } from './img';
import { setBusy, getState } from './state';

/** Long side we keep for scene photos: plenty for a phone screen, bounded memory on iOS. */
export const WORK_SIZE = 2048;

const MODEL_NAMES: Record<string, string> = { depth: 'depth model', segment: 'selection model', matte: 'fine-edge model' };
function onProgress(p: MlProgress) {
  if (p.stage === 'download' && p.total) {
    const name = Object.entries(MODEL_NAMES).find(([k]) => p.model.toLowerCase().includes(k))?.[1] ?? 'model';
    const mb = (n: number) => (n / 1e6).toFixed(0);
    const b = getState().busy;
    if (!b) return; // background loads (e.g. the selection model) report through their own UI
    setBusy(`${b.label.split(' · ')[0]} · downloading ${name} ${mb(p.loaded ?? 0)}/${mb(p.total)} MB (one time)`, (p.loaded ?? 0) / p.total);
  }
}
let mlc: MlClient | null = null;
export const ml = () => (mlc ??= new MlClient({ onProgress }));

/* ------------------------------ frames ------------------------------ */

export interface FrameRuntime { bitmap: ImageBitmap; metric?: FloatImage; floor?: GrayImage }
const runtimes = new Map<string, FrameRuntime>();

export async function frameRuntime(frame: Frame): Promise<FrameRuntime> {
  let rt = runtimes.get(frame.id);
  if (!rt) {
    rt = { bitmap: await decode(frame.image) };
    runtimes.set(frame.id, rt);
    if (runtimes.size > 3) {
      const oldest = runtimes.keys().next().value!;
      if (oldest !== frame.id) { runtimes.get(oldest)?.bitmap.close(); runtimes.delete(oldest); }
    }
  }
  return rt;
}

export interface FrameSource {
  image: Blob | ImageBitmap;
  /** Intrinsics for the source image size, when the camera module knows the lens. */
  intrinsics?: Intrinsics;
  upCam?: Vec3;
  rotation?: number[];
  maxSize?: number;
}

/** Normalises any capture into a Frame (bounded size, JPEG) and runs monocular depth on it. */
export async function createFrame(src: FrameSource): Promise<Frame> {
  const bmp = src.image instanceof Blob ? await decode(src.image) : src.image;
  const { width, height } = fitSize(bmp.width, bmp.height, src.maxSize ?? WORK_SIZE);
  const canvas = drawToCanvas(bmp, width, height);
  const image = await canvasToBlob(canvas, 'image/jpeg', 0.92);
  const k0 = src.intrinsics ?? defaultIntrinsics(bmp.width, bmp.height);
  const s = width / bmp.width;
  const intrinsics: Intrinsics = { width, height, fx: k0.fx * s, fy: k0.fy * s, cx: k0.cx * s, cy: k0.cy * s };
  const id = uid();
  const work = await createImageBitmap(canvas);
  runtimes.set(id, { bitmap: work });
  const rawDepth = await ml().estimateDepth(await createImageBitmap(canvas));
  if (src.image instanceof Blob) bmp.close();
  return { id, image, width, height, intrinsics, sensorUpCam: src.upCam, sensorRotation: src.rotation, rawDepth, capturedAt: Date.now() };
}

/** (Re)solves metric calibration for a frame and caches the metric depth + floor mask. */
export async function calibrateFrame(frame: Frame, references: ReferenceMeasurement[] = [], cameraHeight?: number): Promise<DepthCalibration> {
  if (!frame.rawDepth) throw new Error('Frame has no depth yet');
  const out = await algo.calibrate({ raw: frame.rawDepth, intrinsics: frame.intrinsics, upCam: frame.sensorUpCam, cameraHeight, references });
  frame.calibration = out.calibration;
  const rt = await frameRuntime(frame);
  rt.metric = out.metric;
  rt.floor = out.floor;
  return out.calibration;
}

export async function ensureMetric(frame: Frame, references: ReferenceMeasurement[] = []): Promise<FrameRuntime> {
  const rt = await frameRuntime(frame);
  if (!rt.metric) {
    const userH = frame.calibration?.scaleSource === 'user-height' ? frame.calibration.cameraHeight : undefined;
    await calibrateFrame(frame, references, userH);
  }
  return rt;
}

export async function createScene(src: FrameSource, name: string): Promise<Scene> {
  const frame = await createFrame(src);
  await calibrateFrame(frame);
  const rt = await frameRuntime(frame);
  const t = fitSize(frame.width, frame.height, 480);
  const thumbnail = await canvasToBlob(drawToCanvas(rt.bitmap, t.width, t.height), 'image/jpeg', 0.8);
  const now = Date.now();
  return {
    id: uid(), name, frame, references: [], thumbnail, createdAt: now, updatedAt: now, activeVariant: 0,
    variants: [{ id: uid(), name: 'Look 1', removals: [], placements: [] }],
  };
}

/* --------------------------- segmentation --------------------------- */

let segFrameId: string | null = null;
export async function prepareSelection(frame: Frame): Promise<void> {
  if (segFrameId === frame.id) return;
  const rt = await frameRuntime(frame);
  segFrameId = null;
  await ml().segmentSetImage(await createImageBitmap(rt.bitmap));
  segFrameId = frame.id;
}
export async function selectAt(frame: Frame, points: SegPoint[], sizeStep = 0): Promise<GrayImage> {
  await prepareSelection(frame);
  const { mask } = await ml().segmentPoints(points, undefined, sizeStep);
  return mask;
}

function maskRegion(mask: GrayImage, growFrac: number, growPx: number): Rect | null {
  const { width: w, height: h, data } = mask;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) if (data[row + x] >= 128) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const g = Math.round(Math.max(x1 - x0, y1 - y0) * growFrac + growPx);
  x0 = Math.max(0, x0 - g); y0 = Math.max(0, y0 - g); x1 = Math.min(w - 1, x1 + g); y1 = Math.min(h - 1, y1 + g);
  return { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
}
function cropMask(mask: GrayImage, r: Rect): GrayImage {
  const out = new Uint8Array(r.width * r.height);
  for (let y = 0; y < r.height; y++) out.set(mask.data.subarray((r.y + y) * mask.width + r.x, (r.y + y) * mask.width + r.x + r.width), y * r.width);
  return { width: r.width, height: r.height, data: out };
}
function cropBitmap(bmp: ImageBitmap, r: Rect) {
  const c = makeCanvas(r.width, r.height);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, r.x, r.y, r.width, r.height, 0, 0, r.width, r.height);
  return c;
}

export interface Lifted { artifact: Artifact; out: LiftOut }

/** Cuts the selected object out of the frame with a refined alpha matte and measures it. */
export async function liftSelection(frame: Frame, mask: GrayImage, opts: { hq?: boolean; source: 'room' | 'store'; name?: string; references?: ReferenceMeasurement[] }): Promise<Lifted> {
  const rt = await ensureMetric(frame, opts.references);
  const region = maskRegion(mask, 0.08, 16);
  if (!region) throw new Error('Nothing selected');
  const cc = cropBitmap(rt.bitmap, region);
  const crop = { width: region.width, height: region.height, data: cc.getContext('2d')!.getImageData(0, 0, region.width, region.height).data };
  let matte: GrayImage | undefined;
  if (opts.hq && (await ml().backend()).matteAvailable) {
    try { matte = await ml().matte(await createImageBitmap(cc)); } catch (e) { console.warn('HQ matte unavailable, using standard refinement', e); }
  }
  const out = await algo.lift({ crop, coarse: cropMask(mask, region), matte, region, metric: rt.metric!, intrinsics: frame.intrinsics, calibration: frame.calibration! });
  const view: ArtifactView = {
    cutout: await rgbaToBlob(out.cutout), width: out.cutout.width, height: out.cutout.height,
    metric: out.quad, pitch: pitchFromUp(frame.calibration!.upCam), sourceLight: meanLight(rt.bitmap),
  };
  const artifact: Artifact = {
    id: uid(), name: opts.name ?? 'Object', size: out.size, sizeIsMeasured: false, views: [view], source: opts.source, createdAt: Date.now(),
  };
  return { artifact, out };
}

/** Rescales an artifact so one of its dimensions equals a user measurement (uniform: keeps proportions). */
export function applyMeasuredSize(a: Artifact, dim: 'width' | 'height' | 'depth', metres: number): Artifact {
  const f = metres / a.size[dim];
  if (!isFinite(f) || f <= 0) return a;
  return {
    ...a, sizeIsMeasured: true,
    size: { width: a.size.width * f, height: a.size.height * f, depth: a.size.depth * f },
    views: a.views.map((v) => ({ ...v, metric: { width: v.metric.width * f, height: v.metric.height * f, groundOffset: v.metric.groundOffset * f } })),
  };
}

/** Erases the selected object: reconstructs the background colour and the depth behind it. */
export async function removeSelection(frame: Frame, mask: GrayImage, lifted?: Lifted): Promise<Removal> {
  const rt = await ensureMetric(frame);
  const region = maskRegion(mask, 0.6, 48);
  if (!region) throw new Error('Nothing selected');
  const cc = cropBitmap(rt.bitmap, region);
  const crop = { width: region.width, height: region.height, data: cc.getContext('2d')!.getImageData(0, 0, region.width, region.height).data };
  const out = await algo.remove({ crop, mask: cropMask(mask, region), region, metric: rt.metric!, intrinsics: frame.intrinsics, calibration: frame.calibration! });
  return {
    id: uid(), rect: out.rect, mask: out.mask, patch: await rgbaToBlob(out.patch), depth: out.depth,
    footprint: lifted ? { position: lifted.out.position, size: lifted.out.size } : undefined,
    artifactId: lifted?.artifact.id,
  };
}

export { toRgba };
