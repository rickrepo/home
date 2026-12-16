import { describe, expect, it } from 'vitest';
import type { DepthCalibration, FloatImage, GrayImage, Rect, Vec3 } from '../core/types';
import {
  camToWorld, defaultIntrinsics, estimateObject, measureDistance, mulMat3Vec, project, rayFloorHit, sampleDepth,
  solveCalibration, toMetricDepth, unproject, upFromPitchRoll, worldFromCamRotation, worldToCam,
} from './index';
import type { Box } from './testing/synth';
import { cameraRotation, demoScene, renderScene, rotY, toDisparity } from './testing/synth';

const D = Math.PI / 180;
const W = 518, H = 392;

function setup(pitch: number, roll: number, yaw: number, pos: [number, number], h = 1.45) {
  const scene = demoScene();
  const k = defaultIntrinsics(W, H);
  const R = cameraRotation(yaw, pitch, roll);
  const r = renderScene(scene, [pos[0], h, pos[1]], R, k);
  const up = upFromPitchRoll(pitch, roll);
  const truthCal: DepthCalibration = { kind: 'relative-disparity', a: 1, b: 0, upCam: up, cameraHeight: h, floorConfidence: 1, scaleSource: 'user-height' };
  /** room coords -> the single-photo world frame of the calibration (camera above origin, heading -Z) */
  const toPhotoWorld = (p: Vec3): Vec3 => mulMat3Vec(rotY(-yaw), [p[0] - pos[0], p[1], p[2] - pos[1]]);
  return { scene, k, R, r, up, truthCal, toPhotoWorld, h };
}

function maskOf(id: Int16Array, which: number, scale = 1): { mask: GrayImage; rect: Rect } {
  let x0 = W, x1 = -1, y0 = H, y1 = -1;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (id[y * W + x] === which) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  const rect = { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
  const mw = Math.max(1, Math.round(rect.width * scale)), mh = Math.max(1, Math.round(rect.height * scale));
  const data = new Uint8Array(mw * mh);
  for (let y = 0; y < mh; y++)
    for (let x = 0; x < mw; x++) {
      const sx = Math.min(W - 1, x0 + Math.floor(((x + 0.5) * rect.width) / mw));
      const sy = Math.min(H - 1, y0 + Math.floor(((y + 0.5) * rect.height) / mh));
      data[y * mw + x] = id[sy * W + sx] === which ? 255 : 0;
    }
  return { mask: { width: mw, height: mh, data }, rect };
}

/** Ground-truth extents of a box as seen from the camera (photo-world coordinates). */
function boxTruth(b: Box, toPhotoWorld: (p: Vec3) => Vec3) {
  const corners: Vec3[] = [];
  for (const x of [b.min[0], b.max[0]]) for (const z of [b.min[2], b.max[2]]) corners.push(toPhotoWorld([x, 0, z]));
  const c = toPhotoWorld([(b.min[0] + b.max[0]) / 2, 0, (b.min[2] + b.max[2]) / 2]);
  const n = Math.hypot(c[0], c[2]);
  const f = [c[0] / n, c[2] / n], l = [-f[1], f[0]];
  const lat = corners.map((p) => p[0] * l[0] + p[2] * l[1]);
  const fwd = corners.map((p) => p[0] * f[0] + p[2] * f[1]);
  return {
    width: Math.max(...lat) - Math.min(...lat),
    depth: Math.max(...fwd) - Math.min(...fwd),
    height: b.max[1] - b.min[1],
    centre: c,
    front: Math.min(...fwd),
  };
}

describe('sampling & distances', () => {
  it('sampleDepth: bilinear at any resolution, pixel centres at +0.5, edge-aware mode', () => {
    const d: FloatImage = { width: 2, height: 2, data: Float32Array.from([1, 2, 3, 4]) };
    expect(sampleDepth(d, 50, 50, 200, 200)).toBeCloseTo(1, 6); // centre of pixel (0,0)
    expect(sampleDepth(d, 100, 100, 200, 200)).toBeCloseTo(2.5, 6);
    expect(sampleDepth(d, 150, 50, 200, 200)).toBeCloseTo(2, 6);
    expect(sampleDepth(d, 0, 0, 200, 200)).toBeCloseTo(1, 6); // clamped
    expect(sampleDepth(d, 100, 100, 200, 200, 'min-neighbour')).toBe(1);
    const flat: FloatImage = { width: 2, height: 2, data: Float32Array.from([2, 2.02, 2.04, 2.02]) };
    expect(sampleDepth(flat, 100, 100, 200, 200, 'min-neighbour')).toBeCloseTo(2.02, 5);
    const holes: FloatImage = { width: 2, height: 2, data: Float32Array.from([NaN, 2, 0, 2]) };
    expect(sampleDepth(holes, 100, 100, 200, 200)).toBeCloseTo(2, 6);
  });

  it('measureDistance and rayFloorHit match the true scene geometry', () => {
    const s = setup(16 * D, 2 * D, -0.2, [0.3, 1.9]);
    // coffee table (box 1): top edge length along z is 0.9 m, height 0.45 m
    const b = s.scene.boxes[1];
    const pix = (p: Vec3) => {
      const c = worldToCam(s.toPhotoWorld(p), s.truthCal);
      const [u, v] = project(c, s.k);
      return [u, v] as [number, number];
    };
    // two points on the table top, slightly inside the edges
    const pA = pix([b.min[0] + 0.05, b.max[1], b.min[2] + 0.05]);
    const pB = pix([b.min[0] + 0.05, b.max[1], b.max[2] - 0.05]);
    expect(measureDistance(pA, pB, s.r.depth, s.k)).toBeCloseTo(0.8, 2);
    expect(Math.abs(measureDistance(pA, pB, s.r.depth, s.k) - 0.8) / 0.8).toBeLessThan(0.03);
    // floor points: ray-floor intersection equals the true floor point
    let seen = 0;
    for (const fp of [[0.2, 0, 0.4], [-0.8, 0, -0.9], [0.6, 0, -1.6], [0.3, 0, -0.5], [0.5, 0, 0.2]] as Vec3[]) {
      const [u, v] = pix(fp);
      const hit = rayFloorHit(u, v, s.k, s.truthCal)!;
      const want = s.toPhotoWorld(fp);
      expect(hit[0]).toBeCloseTo(want[0], 4);
      expect(hit[2]).toBeCloseTo(want[2], 4);
      // and agrees with the depth map where the floor point is actually visible
      if (!(u > 2 && v > 2 && u < W - 2 && v < H - 2) || s.r.id[Math.floor(v) * W + Math.floor(u)] !== 0) continue;
      seen++;
      const viaDepth = camToWorld(unproject(u, v, sampleDepth(s.r.depth, u, v, W, H), s.k), s.truthCal);
      expect(Math.hypot(viaDepth[0] - want[0], viaDepth[2] - want[2])).toBeLessThan(0.03);
    }
    expect(seen).toBeGreaterThanOrEqual(2);
  });
});

describe('estimateObject', () => {
  it('true depth: box sizes within 5 %, position on the floor, ground row', () => {
    for (const [bi, scale, yaw] of [[0, 1, 0.3], [1, 1, -0.2], [1, 0.5, -0.2], [1, 2, -0.2]] as const) {
      const s = setup(16 * D, 2 * D, yaw, [0.3, 1.9]);
      const { mask, rect } = maskOf(s.r.id, 10 + bi, scale);
      const t = boxTruth(s.scene.boxes[bi], s.toPhotoWorld);
      const e = estimateObject(mask, rect, s.r.depth, s.k, s.truthCal);
      console.log(`box ${bi} (mask x${scale}): width ${e.size.width.toFixed(3)}/${t.width.toFixed(3)}  height ${e.size.height.toFixed(3)}/${t.height.toFixed(3)}  depth ${e.size.depth.toFixed(3)}/${t.depth.toFixed(3)}  dist ${e.distance.toFixed(2)}`);
      expect(e.floorStanding).toBe(true);
      expect(Math.abs(e.size.width - t.width) / t.width).toBeLessThan(0.05);
      expect(Math.abs(e.size.height - t.height) / t.height).toBeLessThan(0.05);
      // front-back extent is a lower bound (far edges of the top face are grazing / hidden)
      expect(e.size.depth).toBeLessThan(t.depth * 1.05);
      expect(e.size.depth).toBeGreaterThan(t.depth * 0.6);
      expect(e.position[1]).toBe(0);
      // lateral position is accurate; along the view the centre is biased towards the camera by the missing depth
      expect(Math.hypot(e.position[0] - t.centre[0], e.position[2] - t.centre[2])).toBeLessThan(0.08 + (t.depth - e.size.depth) / 2);
      expect(Math.abs(e.distance - (t.front + 0.02)) / t.front).toBeLessThan(0.12);
      expect(e.groundRow).toBeGreaterThan(rect.height * 0.95);
      expect(e.groundRow).toBeLessThanOrEqual(rect.height + 1e-6);
      expect(e.depthIsLowerBound).toBe(true);
    }
  });

  it('end to end on simulated network output (noise, bending, edge blur): within ~5 %', () => {
    for (const [bi, yaw] of [[0, 0.3], [1, -0.2]] as const) {
      const s = setup(18 * D, -1.5 * D, yaw, [0.3, 1.9]);
      const raw = toDisparity(s.r.depth, { a: 0.3, b: 0.05, noise: 0.003, bend: 0.015, blur: 2, seed: 5 });
      const cal = solveCalibration(raw, s.k, { upCam: upFromPitchRoll(19 * D, -1 * D), cameraHeight: s.h });
      const depth = toMetricDepth(raw, cal);
      const { mask, rect } = maskOf(s.r.id, 10 + bi);
      const t = boxTruth(s.scene.boxes[bi], s.toPhotoWorld);
      const e = estimateObject(mask, rect, depth, s.k, cal);
      console.log(`e2e box ${bi}: width ${e.size.width.toFixed(3)}/${t.width.toFixed(3)}  height ${e.size.height.toFixed(3)}/${t.height.toFixed(3)}  depth ${e.size.depth.toFixed(3)}/${t.depth.toFixed(3)}`);
      expect(e.floorStanding).toBe(true);
      expect(Math.abs(e.size.width - t.width) / t.width).toBeLessThan(0.06);
      expect(Math.abs(e.size.height - t.height) / t.height).toBeLessThan(0.06);
      expect(e.size.depth).toBeLessThan(t.depth * 1.1);
    }
  });

  it('wall-mounted object is not floor-standing; empty mask is safe', () => {
    const s = setup(5 * D, 0, 0, [0, 1.5]);
    s.scene.boxes.push({ min: [-0.5, 1.2, -2.5], max: [0.5, 1.8, -2.42] }); // picture on the far wall
    const r = renderScene(s.scene, [0, s.h, 1.5], s.R, s.k);
    const { mask, rect } = maskOf(r.id, 10 + s.scene.boxes.length - 1);
    const e = estimateObject(mask, rect, r.depth, s.k, s.truthCal);
    expect(e.floorStanding).toBe(false);
    expect(e.size.width).toBeCloseTo(1.0, 1);
    expect(e.size.height).toBeCloseTo(0.6, 1);
    expect(e.position[1]).toBeCloseTo(1.2, 1);
    expect(e.groundRow).toBeGreaterThan(rect.height); // the floor is below the object
    expect(e.distance).toBeGreaterThan(3.8);
    expect(e.distance).toBeLessThan(4.0);
    const none = estimateObject({ width: 4, height: 4, data: new Uint8Array(16) }, { x: 0, y: 0, width: 4, height: 4 }, r.depth, s.k, s.truthCal);
    expect(none.samples).toBe(0);
    expect(none.size.width).toBe(0);
  });
});
