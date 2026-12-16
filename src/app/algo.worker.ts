/// <reference lib="webworker" />
/**
 * CPU worker: matting, inpainting, calibration and room fusion run here so the UI thread never janks.
 * One RPC per user-level operation (few round trips, large buffers transferred).
 */
import type {
  RgbaImage, GrayImage, FloatImage, RawDepth, Intrinsics, DepthCalibration, ReferenceMeasurement, Rect, Vec3,
} from '../core/types';
import * as im from '../imaging';
import * as geo from '../geometry';

export interface CalibrateIn { raw: RawDepth; intrinsics: Intrinsics; upCam?: Vec3; cameraHeight?: number; references?: ReferenceMeasurement[] }
export interface CalibrateOut { calibration: DepthCalibration; metric: FloatImage; floor: GrayImage }

export interface LiftIn {
  /** Crop of the image around the object, its coarse mask, and optional HQ matte (all `region` sized). */
  crop: RgbaImage; coarse: GrayImage; matte?: GrayImage; region: Rect;
  metric: FloatImage; intrinsics: Intrinsics; calibration: DepthCalibration;
}
export interface LiftOut {
  cutout: RgbaImage; alpha: GrayImage; rect: Rect;
  size: { width: number; height: number; depth: number };
  position: Vec3; floorStanding: boolean; distance: number;
  quad: { width: number; height: number; groundOffset: number };
}

export interface RemoveIn { crop: RgbaImage; mask: GrayImage; region: Rect; metric: FloatImage; intrinsics: Intrinsics; calibration: DepthCalibration }
export interface RemoveOut { rect: Rect; patch: RgbaImage; mask: GrayImage; depth: FloatImage }

function calibrate(a: CalibrateIn): CalibrateOut {
  const calibration = geo.solveCalibration(a.raw, a.intrinsics, { upCam: a.upCam, cameraHeight: a.cameraHeight, references: a.references });
  return { calibration, metric: geo.toMetricDepth(a.raw, calibration), floor: geo.floorMask(a.raw, a.intrinsics, calibration) };
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** World-space intersection of a pixel ray with the plane through p0 with normal n. */
function rayPlane(u: number, v: number, k: Intrinsics, c: DepthCalibration, p0: Vec3, n: Vec3): Vec3 | null {
  const cam = geo.camToWorld([0, 0, 0], c);
  const far = geo.camToWorld(geo.unproject(u, v, 1, k), c);
  const d = sub(far, cam);
  const denom = dot(n, d);
  if (Math.abs(denom) < 1e-6) return null;
  const t = dot(n, sub(p0, cam)) / denom;
  if (!(t > 0) || t > 200) return null;
  return [cam[0] + d[0] * t, cam[1] + d[1] * t, cam[2] + d[2] * t];
}

function lift(a: LiftIn): LiftOut {
  const { crop, region, intrinsics: k, calibration: c } = a;
  let coarse = im.largestComponent(a.coarse, { keepWithin: 0.08 });
  let cutout: RgbaImage, alpha: GrayImage, local: Rect;
  if (a.matte) {
    // HQ matte decides the edge; the tap-selected mask decides WHICH object.
    const span = Math.max(crop.width, crop.height);
    const gate = im.blurGray(im.dilate(coarse, Math.max(4, Math.round(span * 0.02))), 2);
    const full = new Uint8Array(a.matte.data.length);
    for (let i = 0; i < full.length; i++) full[i] = (a.matte.data[i] * gate.data[i] + 127) / 255;
    const fa: GrayImage = { width: crop.width, height: crop.height, data: full };
    const b = im.maskBounds(fa, 24);
    if (b && im.maskArea(fa) > 0.35 * im.maskArea(coarse)) {
      const pad = 12;
      const x0 = Math.max(0, b.x - pad), y0 = Math.max(0, b.y - pad);
      local = { x: x0, y: y0, width: Math.min(crop.width, b.x + b.width + pad) - x0, height: Math.min(crop.height, b.y + b.height + pad) - y0 };
      alpha = im.cropGray(fa, local);
      cutout = im.cropRgba(im.decontaminate(crop, fa), local);
    } else {
      ({ cutout, alpha, rect: local } = im.liftObject(crop, coarse, { pad: 12 }));
    }
  } else {
    ({ cutout, alpha, rect: local } = im.liftObject(crop, coarse, { pad: 12 }));
  }
  const rect: Rect = { x: region.x + local.x, y: region.y + local.y, width: local.width, height: local.height };

  const est = geo.estimateObject(alpha, rect, a.metric, k, c);

  // Anchor: where the object's bottom-centre meets the floor.
  const b = im.maskBounds(alpha, 128) ?? { x: 0, y: 0, width: alpha.width, height: alpha.height };
  const groundRow = Math.min(alpha.height, Math.max(1, Math.round(est.groundRow) || b.y + b.height));
  let sx = 0, sn = 0;
  const band = Math.max(2, Math.round(b.height * 0.1));
  for (let y = Math.max(0, groundRow - band); y < Math.min(alpha.height, groundRow + 1); y++)
    for (let x = 0; x < alpha.width; x++) if (alpha.data[y * alpha.width + x] >= 128) { sx += x; sn++; }
  const uc = rect.x + (sn ? sx / sn : b.x + b.width / 2) + 0.5;
  const vg = rect.y + groundRow;
  const cam = geo.camToWorld([0, 0, 0], c);
  let hit: Vec3 | null = est.floorStanding ? geo.rayFloorHit(uc, vg, k, c) : null;
  if (hit && Math.hypot(hit[0] - cam[0], hit[2] - cam[2]) > 40) hit = null;
  const position: Vec3 = hit ?? geo.camToWorld(geo.unproject(uc, vg, est.distance, k), c);

  // Upright quad through the anchor, facing the camera horizontally.
  let nx = cam[0] - position[0], nz = cam[2] - position[2];
  const nl = Math.hypot(nx, nz) || 1;
  const n: Vec3 = [nx / nl, 0, nz / nl];
  const zc = Math.max(0.05, geo.worldToCam(position, c)[2]);
  const top = rayPlane(uc, rect.y, k, c, position, n);
  const bot = rayPlane(uc, rect.y + rect.height, k, c, position, n);
  const vm = rect.y + rect.height / 2;
  const left = rayPlane(rect.x, vm, k, c, position, n);
  const right = rayPlane(rect.x + rect.width, vm, k, c, position, n);
  let quad = { width: (rect.width * zc) / k.fx, height: (rect.height * zc) / k.fy, groundOffset: ((rect.height - groundRow) * zc) / k.fy };
  if (top && bot && left && right) {
    const h = top[1] - bot[1];
    const w = Math.hypot(right[0] - left[0], right[2] - left[2]);
    if (h > 0.01 && w > 0.01 && h < quad.height * 2.5 && w < quad.width * 2.5) quad = { width: w, height: h, groundOffset: Math.max(0, position[1] - bot[1]) };
  }
  return { cutout, alpha, rect, size: est.size, position, floorStanding: est.floorStanding, distance: est.distance, quad };
}

function remove(a: RemoveIn): RemoveOut {
  const { crop, region, metric, intrinsics: k, calibration: c } = a;
  const span = Math.max(crop.width, crop.height);
  // Grow the mask so soft edges and the contact shadow go too.
  const hard = im.dilate(a.mask, Math.max(5, Math.round(span * 0.018)));

  // --- depth behind the object (at depth-map resolution) ---
  const sx = metric.width / k.width, sy = metric.height / k.height;
  const dx0 = Math.max(0, Math.floor(region.x * sx)), dy0 = Math.max(0, Math.floor(region.y * sy));
  const dx1 = Math.min(metric.width, Math.ceil((region.x + region.width) * sx)), dy1 = Math.min(metric.height, Math.ceil((region.y + region.height) * sy));
  const drect: Rect = { x: dx0, y: dy0, width: Math.max(1, dx1 - dx0), height: Math.max(1, dy1 - dy0) };
  const dcrop = im.cropFloat(metric, drect);
  const dmask = im.dilate(im.resizeGray(hard, drect.width, drect.height), 2);
  const filled = im.fillFloat(dcrop, dmask);
  const labels = new Uint8Array(drect.width * drect.height);
  for (let y = 0; y < drect.height; y++) {
    for (let x = 0; x < drect.width; x++) {
      const i = y * drect.width + x;
      const fz = geo.floorDepthAt((drect.x + x + 0.5) / sx, (drect.y + y + 0.5) / sy, k, c);
      if (dmask.data[i] >= 128 && filled.data[i] > fz) filled.data[i] = fz; // nothing can be seen through the floor
      labels[i] = isFinite(fz) && fz <= filled.data[i] * 1.05 ? 0 : 1;
    }
  }
  // --- colour ---
  const guide = new Uint8Array(crop.width * crop.height);
  for (let y = 0; y < crop.height; y++) {
    const gy = Math.min(drect.height - 1, Math.floor(((y + 0.5) / crop.height) * drect.height));
    for (let x = 0; x < crop.width; x++) {
      const gx = Math.min(drect.width - 1, Math.floor(((x + 0.5) / crop.width) * drect.width));
      guide[y * crop.width + x] = labels[gy * drect.width + gx];
    }
  }
  const patch = im.inpaint(crop, hard, { guide, maxSize: 640 });
  const feather = im.blurGray(im.dilate(hard, 3), 3);
  for (let i = 0; i < feather.data.length; i++) patch.data[i * 4 + 3] = feather.data[i];
  // depth patch is only valid inside the (dilated) mask
  for (let i = 0; i < filled.data.length; i++) if (dmask.data[i] < 128) filled.data[i] = NaN;
  return { rect: region, patch, mask: a.mask, depth: filled };
}

function frameQuality(img: RgbaImage) {
  const clip = im.exposureClipping(img);
  return { sharpness: im.sharpness(img), signature: im.frameSignature(img), over: clip.over, under: clip.under };
}

const handlers: Record<string, (a: any) => any> = {
  calibrate, lift, remove, frameQuality,
  selectKeyframes: (a: { frames: { sharpness: number; signature: Float32Array; time: number }[]; count: number }) => im.selectKeyframes(a.frames, a.count),
  fuse: (a: { frames: geo.ScanFrame[]; opts?: Parameters<typeof geo.fuseRoomScan>[1] }) => geo.fuseRoomScan(a.frames, a.opts),
  measure: (a: { p0: [number, number]; p1: [number, number]; metric: FloatImage; intrinsics: Intrinsics }) => geo.measureDistance(a.p0, a.p1, a.metric, a.intrinsics),
};

self.onmessage = (e: MessageEvent<{ id: number; op: string; args: unknown }>) => {
  const { id, op, args } = e.data;
  try {
    const fn = handlers[op];
    if (!fn) throw new Error(`Unknown op ${op}`);
    (self as unknown as Worker).postMessage({ id, result: fn(args) });
  } catch (err) {
    (self as unknown as Worker).postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
};
