import { describe, expect, it } from 'vitest';
import type { Intrinsics, RawDepth, ReferenceMeasurement, Vec3 } from '../core/types';
import {
  defaultIntrinsics, floorMask, pitchFromUp, rawToMetric, rollFromUp, solveCalibration, toMetricDepth, unproject,
  upFromPitchRoll,
} from './index';
import type { SynthScene } from './testing/synth';
import { cameraRotation, demoScene, renderScene, toDisparity } from './testing/synth';

const D = Math.PI / 180;

interface View {
  raw: RawDepth;
  k: Intrinsics;
  truth: Float32Array;
  id: Int16Array;
  up: Vec3;
  h: number;
  floorFraction: number;
}

function makeView(o: {
  scene?: SynthScene; pos?: [number, number]; h?: number; yaw?: number; pitch: number; roll?: number; focal35?: number;
  w?: number; hgt?: number; a?: number; b?: number; noise?: number; bend?: number; blur?: number; seed?: number;
}): View {
  const scene = o.scene ?? demoScene();
  const W = o.w ?? 518, H = o.hgt ?? 392;
  const k = defaultIntrinsics(W, H, o.focal35 ?? 26);
  const h = o.h ?? 1.45;
  const pos = o.pos ?? [0.3, 1.9];
  const R = cameraRotation(o.yaw ?? 0.35, o.pitch, o.roll ?? 0);
  const r = renderScene(scene, [pos[0], h, pos[1]], R, k);
  const raw = toDisparity(r.depth, { a: o.a ?? 0.21, b: o.b ?? 0.07, noise: o.noise ?? 0, bend: o.bend ?? 0, blur: o.blur ?? 0, seed: o.seed ?? 7 });
  let fl = 0;
  for (let i = 0; i < r.id.length; i++) if (r.id[i] === 0) fl++;
  return { raw, k, truth: r.depth.data, id: r.id, up: upFromPitchRoll(o.pitch, o.roll ?? 0), h, floorFraction: fl / r.id.length };
}

/** Relative depth error statistics (ignoring silhouettes, where blur mixes depths). */
function depthError(v: View, z: Float32Array): { median: number; p90: number } {
  const W = v.raw.width, H = v.raw.height;
  const errs: number[] = [];
  for (let y = 4; y < H - 4; y += 3)
    for (let x = 4; x < W - 4; x += 3) {
      const i = y * W + x;
      // skip pixels near a depth edge
      const t = v.truth[i];
      if (Math.abs(v.truth[i - 4] - t) > 0.05 * t || Math.abs(v.truth[i + 4] - t) > 0.05 * t || Math.abs(v.truth[i - 4 * W] - t) > 0.05 * t || Math.abs(v.truth[i + 4 * W] - t) > 0.05 * t) continue;
      errs.push(Math.abs(z[i] - t) / t);
    }
  errs.sort((a, b) => a - b);
  return { median: errs[errs.length >> 1], p90: errs[Math.floor(errs.length * 0.9)] };
}

const angleBetween = (a: Vec3, b: Vec3) => Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])) / D;
const NOISY = { noise: 0.004, bend: 0.02, blur: 2 };
const log = (name: string, v: View, c: ReturnType<typeof solveCalibration>, e: { median: number; p90: number }) =>
  console.log(
    `${name}: floor ${(v.floorFraction * 100).toFixed(0)}%  up err ${angleBetween(c.upCam, v.up).toFixed(2)}° (pitch ${(c.pitch / D).toFixed(1)} roll ${(c.roll / D).toFixed(1)})  depth err median ${(e.median * 100).toFixed(2)}% p90 ${(e.p90 * 100).toFixed(2)}%  conf ${c.floorConfidence.toFixed(2)} h ${c.cameraHeight.toFixed(3)}`,
  );

describe('solveCalibration (synthetic box room)', () => {
  it('exact data, sensor up prior: recovers a, b', () => {
    const v = makeView({ pitch: 18 * D, roll: 2 * D });
    const c = solveCalibration(v.raw, v.k, { upCam: v.up, cameraHeight: v.h });
    const e = depthError(v, toMetricDepth(v.raw, c).data);
    log('exact+prior', v, c, e);
    expect(c.scaleSource).toBe('user-height');
    expect(c.fallback).toBe(false);
    expect(angleBetween(c.upCam, v.up)).toBeLessThan(0.7);
    expect(c.a).toBeGreaterThan(0.21 * 0.96);
    expect(c.a).toBeLessThan(0.21 * 1.04);
    expect(Math.abs(c.b - 0.07)).toBeLessThan(0.012);
    expect(e.median).toBeLessThan(0.015);
    expect(e.p90).toBeLessThan(0.03);
    expect(rawToMetric(v.raw.data[1000], c)).toBeCloseTo(toMetricDepth(v.raw, c).data[1000], 5);
  });

  it('noisy, bent, blurred data with a 2° wrong sensor prior', () => {
    for (const [pitch, roll, yaw] of [[12, 1.5, 0.35], [30, -3, -0.5], [4, 0, 0.1], [48, 2, 0.8]] as const) {
      const v = makeView({ pitch: pitch * D, roll: roll * D, yaw, ...NOISY, seed: 3 + pitch });
      const prior = upFromPitchRoll((pitch + 1.6) * D, (roll - 1.2) * D);
      const c = solveCalibration(v.raw, v.k, { upCam: prior, cameraHeight: v.h });
      const e = depthError(v, toMetricDepth(v.raw, c).data);
      log(`noisy+prior pitch ${pitch}`, v, c, e);
      expect(angleBetween(c.upCam, v.up)).toBeLessThan(2.5);
      expect(e.median).toBeLessThan(0.04);
      expect(e.p90).toBeLessThan(0.08);
    }
  });

  it('no prior (imported photo): pitch & roll found from floor + vertical walls', () => {
    for (const [pitch, roll, yaw, f35] of [[10, 0, 0.35, 26], [25, 3, -0.6, 26], [3, -2, 0.2, 26], [40, 1, 0.9, 26], [15, -4, -0.4, 16], [12, 2, 0.5, 35]] as const) {
      const v = makeView({ pitch: pitch * D, roll: roll * D, yaw, focal35: f35, ...NOISY, seed: 11 + pitch });
      const c = solveCalibration(v.raw, v.k, { cameraHeight: v.h });
      const e = depthError(v, toMetricDepth(v.raw, c).data);
      log(`no prior pitch ${pitch} roll ${roll} f${f35}`, v, c, e);
      expect(c.fallback).toBe(false);
      expect(Math.abs(pitchFromUp(c.upCam) / D - pitch)).toBeLessThan(3);
      expect(Math.abs(rollFromUp(c.upCam) / D - roll)).toBeLessThan(2);
      expect(e.median).toBeLessThan(0.04);
      expect(e.p90).toBeLessThan(0.09);
    }
  });

  it('only ~10 % floor visible, furniture standing on it', () => {
    const scene = demoScene();
    scene.boxes.push({ min: [-1.2, 0, 0.2], max: [0.2, 0.8, 1.1] }); // big table right in front
    const v = makeView({ scene, pitch: 11 * D, roll: 1 * D, yaw: 0.25, pos: [0.4, 2.2], ...NOISY });
    expect(v.floorFraction).toBeGreaterThan(0.08);
    expect(v.floorFraction).toBeLessThan(0.16);
    for (const withPrior of [true, false]) {
      const c = solveCalibration(v.raw, v.k, { upCam: withPrior ? upFromPitchRoll(12.5 * D, 0) : undefined, cameraHeight: v.h });
      const e = depthError(v, toMetricDepth(v.raw, c).data);
      log(`small floor prior=${withPrior}`, v, c, e);
      expect(c.fallback).toBe(false);
      expect(angleBetween(c.upCam, v.up)).toBeLessThan(3);
      expect(e.median).toBeLessThan(0.04);
      expect(e.p90).toBeLessThan(0.09);
      // floor mask agrees with the true floor
      const m = floorMask(v.raw, v.k, c);
      let tp = 0, fp = 0, fn = 0;
      for (let i = 0; i < m.data.length; i++) {
        const t = v.id[i] === 0, p = m.data[i] > 0;
        if (t && p) tp++;
        else if (p) fp++;
        else if (t) fn++;
      }
      expect(tp / (tp + fn)).toBeGreaterThan(0.85);
      expect(tp / (tp + fp)).toBeGreaterThan(0.85);
    }
  });

  it('scale from reference measurements instead of camera height', () => {
    const v = makeView({ pitch: 14 * D, roll: -1 * D, h: 1.32, ...NOISY });
    // references: true 3D distances between pixel pairs (as if the user measured them)
    const ref = (p0: [number, number], p1: [number, number]): ReferenceMeasurement => {
      const z = (p: [number, number]) => v.truth[Math.floor(p[1]) * v.raw.width + Math.floor(p[0])];
      const a = unproject(p0[0], p0[1], z(p0), v.k), b = unproject(p1[0], p1[1], z(p1), v.k);
      return { p0, p1, length: Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) };
    };
    const one = solveCalibration(v.raw, v.k, { upCam: v.up, references: [ref([120, 60], [130, 300])] });
    const e1 = depthError(v, toMetricDepth(v.raw, one).data);
    log('1 reference', v, one, e1);
    expect(one.scaleSource).toBe('reference-measurement');
    expect(Math.abs(one.cameraHeight - 1.32) / 1.32).toBeLessThan(0.05);
    expect(e1.median).toBeLessThan(0.05);
    const three = solveCalibration(v.raw, v.k, { references: [ref([120, 60], [130, 300]), ref([400, 80], [420, 330]), ref([200, 200], [330, 215])] });
    const e3 = depthError(v, toMetricDepth(v.raw, three).data);
    log('3 references, no prior', v, three, e3);
    expect(Math.abs(three.cameraHeight - 1.32) / 1.32).toBeLessThan(0.05);
    expect(e3.median).toBeLessThan(0.04);
    // no information at all -> assumed height
    expect(solveCalibration(v.raw, v.k).scaleSource).toBe('assumed-height');
    expect(solveCalibration(v.raw, v.k).cameraHeight).toBe(1.45);
  });

  it("kind 'metric': floor plane fitted in 3D, scale from the model / height", () => {
    const v = makeView({ pitch: 20 * D, roll: 2 * D });
    // metric model that is 12 % off in scale
    const raw: RawDepth = { width: v.raw.width, height: v.raw.height, kind: 'metric', data: v.truth.map((z) => z * 1.12) };
    const m = solveCalibration(raw, v.k);
    expect(m.scaleSource).toBe('metric-model');
    expect(m.a).toBe(1);
    expect(m.cameraHeight).toBeCloseTo(1.45 * 1.12, 1);
    expect(angleBetween(m.upCam, v.up)).toBeLessThan(1);
    const u = solveCalibration(raw, v.k, { cameraHeight: 1.45, upCam: v.up });
    expect(u.scaleSource).toBe('user-height');
    expect(u.a).toBeGreaterThan(0.97 / 1.12);
    expect(u.a).toBeLessThan(1.03 / 1.12);
    const e = depthError(v, toMetricDepth(raw, u).data);
    expect(e.median).toBeLessThan(0.02);
  });

  it('no floor in view: flagged fallback, still a sane positive depth map', () => {
    const v = makeView({ pitch: -40 * D, ...NOISY }); // looking up at wall + ceiling
    expect(v.floorFraction).toBe(0);
    for (const prior of [v.up, undefined]) {
      const c = solveCalibration(v.raw, v.k, { upCam: prior });
      const z = toMetricDepth(v.raw, c).data;
      if (prior) {
        expect(c.fallback).toBe(true);
        expect(c.floorConfidence).toBe(0);
      }
      expect(c.a).toBeGreaterThan(0);
      let mn = Infinity, mx = 0;
      for (const d of z) {
        if (d < mn) mn = d;
        if (d > mx) mx = d;
      }
      expect(mn).toBeGreaterThan(0.2);
      expect(mx).toBeLessThanOrEqual(60);
      expect(Number.isFinite(mx)).toBe(true);
    }
  });

  it('refineUp: false keeps the sensor up exactly (room scans)', () => {
    const v = makeView({ pitch: 22 * D, roll: 1 * D, ...NOISY });
    const c = solveCalibration(v.raw, v.k, { upCam: v.up, cameraHeight: v.h, refineUp: false });
    expect(c.upCam).toEqual(v.up);
    expect(c.fallback).toBe(false);
    const e = depthError(v, toMetricDepth(v.raw, c).data);
    expect(e.median).toBeLessThan(0.03);
    // unit-height calibration is consistent with a, b
    expect(c.unitA / c.cameraHeight).toBeCloseTo(c.a, 9);
    expect(c.unitB / c.cameraHeight).toBeCloseTo(c.b, 9);
  });

  it('a raised horizontal surface (bed / table top) filling the view is not mistaken for the floor when floor is visible', () => {
    const scene = demoScene();
    scene.boxes = [{ min: [-1.6, 0, -1.2], max: [1.0, 0.55, 1.0] }]; // big bed
    const v = makeView({ scene, pitch: 28 * D, yaw: 0.1, pos: [0.2, 2.2], ...NOISY });
    let bedTop = 0;
    for (let i = 0; i < v.id.length; i++) if (v.id[i] === 10) bedTop++;
    expect(bedTop / v.id.length).toBeGreaterThan(v.floorFraction); // the bed is the bigger plane
    for (const prior of [v.up, undefined]) {
      const c = solveCalibration(v.raw, v.k, { upCam: prior, cameraHeight: v.h });
      const e = depthError(v, toMetricDepth(v.raw, c).data);
      log(`bed bigger than floor prior=${!!prior}`, v, c, e);
      expect(e.median).toBeLessThan(0.05);
    }
  });

  it('degenerate inputs do not throw', () => {
    const k = defaultIntrinsics(64, 48);
    const flat: RawDepth = { width: 64, height: 48, kind: 'relative-disparity', data: new Float32Array(64 * 48).fill(1) };
    const c = solveCalibration(flat, k);
    expect(c.fallback).toBe(true);
    expect(Number.isFinite(c.a) && Number.isFinite(c.b)).toBe(true);
    const nan: RawDepth = { width: 64, height: 48, kind: 'relative-disparity', data: new Float32Array(64 * 48).fill(NaN) };
    expect(solveCalibration(nan, k).fallback).toBe(true);
  });

  it('runtime: well under 300 ms on a 518x392 map including the pitch search', () => {
    const v = makeView({ pitch: 12 * D, ...NOISY });
    solveCalibration(v.raw, v.k);
    const t0 = performance.now();
    const N = 10;
    for (let i = 0; i < N; i++) solveCalibration(v.raw, v.k);
    const noPrior = (performance.now() - t0) / N;
    const t1 = performance.now();
    for (let i = 0; i < N; i++) solveCalibration(v.raw, v.k, { upCam: v.up });
    const withPrior = (performance.now() - t1) / N;
    console.log(`solveCalibration 518x392: ${noPrior.toFixed(1)} ms (no prior, full pitch search), ${withPrior.toFixed(1)} ms (sensor prior)`);
    expect(noPrior).toBeLessThan(300);
    expect(withPrior).toBeLessThan(300);
  });
});
