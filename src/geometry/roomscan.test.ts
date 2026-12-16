import { describe, expect, it } from 'vitest';
import type { Intrinsics } from '../core/types';
import { defaultIntrinsics, fuseRoomScan, mulMat3 } from './index';
import type { ScanFrame } from './index';
import type { SynthScene } from './testing/synth';
import { cameraRotation, demoScene, renderScene, rotY, toDisparity } from './testing/synth';
import { makeRng } from './sampling';

const D = Math.PI / 180;

interface ScanSetup { frames: ScanFrame[]; truthDepth: Float32Array[]; k: Intrinsics }

/**
 * Synthetic guided scan: rings of pitches x yaw steps from one spot, portrait phone (26 mm).
 * The scan world frame is rotated by `worldYaw` relative to the room (walls are not axis aligned).
 */
function makeScan(o: { scene?: SynthScene; pos?: [number, number]; h?: number; worldYaw?: number; pitches?: number[]; yawSteps?: number; noise?: number; bend?: number; blur?: number; rotNoiseDeg?: number; w?: number; hgt?: number }): ScanSetup {
  const scene = o.scene ?? demoScene();
  const W = o.w ?? 294, H = o.hgt ?? 392; // 3:4 portrait
  const k = defaultIntrinsics(W, H);
  const h = o.h ?? 1.45;
  const pos = o.pos ?? [0.3, -0.4];
  const pitches = o.pitches ?? [35, 0, -35];
  const steps = o.yawSteps ?? 10;
  const rng = makeRng(99);
  const frames: ScanFrame[] = [];
  const truthDepth: Float32Array[] = [];
  const worldFromRoom = rotY(o.worldYaw ?? 0);
  let idx = 0;
  for (const p of pitches)
    for (let s = 0; s < steps; s++) {
      const yaw = (s / steps) * 2 * Math.PI + (p === 0 ? 0.3 : 0);
      const Rroom = cameraRotation(yaw, p * D, (rng() - 0.5) * 4 * D);
      const r = renderScene(scene, [pos[0], h, pos[1]], Rroom, k);
      const raw = toDisparity(r.depth, { a: 0.1 + rng() * 0.4, b: -0.05 + rng() * 0.2, noise: o.noise ?? 0, bend: o.bend ?? 0, blur: o.blur ?? 0, seed: 100 + idx });
      // sensor rotation with a little yaw noise (compass / gyro drift)
      const e = (o.rotNoiseDeg ?? 0) * D;
      const sensed = e ? mulMat3(rotY((rng() - 0.5) * 2 * e), Rroom) : Rroom;
      // small colour copy
      const cw = 64, ch = Math.round((64 * H) / W);
      const cd = new Uint8ClampedArray(cw * ch * 4);
      for (let y = 0; y < ch; y++)
        for (let x = 0; x < cw; x++) {
          const si = (Math.floor(((y + 0.5) * H) / ch) * W + Math.floor(((x + 0.5) * W) / cw)) * 4;
          cd.set(r.color.data.subarray(si, si + 4), (y * cw + x) * 4);
        }
      frames.push({ id: `f${idx++}`, raw, intrinsics: k, rotation: mulMat3(worldFromRoom, sensed), color: { width: cw, height: ch, data: cd } });
      truthDepth.push(r.depth.data);
    }
  return { frames, truthDepth, k };
}

function depthErrors(s: ScanSetup, res: ReturnType<typeof fuseRoomScan>): number[] {
  // median relative depth error per frame
  return s.frames.map((f, i) => {
    const c = res.calibrations[f.id];
    if (!c) return NaN;
    const errs: number[] = [];
    for (let p = 0; p < f.raw.data.length; p += 37) {
      const z = 1 / (c.a * f.raw.data[p] + c.b);
      errs.push(Math.abs(z - s.truthDepth[i][p]) / s.truthDepth[i][p]);
    }
    errs.sort((a, b) => a - b);
    return errs[errs.length >> 1];
  });
}

const polyArea = (p: [number, number][]) => p.reduce((s, a, i) => s + a[0] * p[(i + 1) % p.length][1] - p[(i + 1) % p.length][0] * a[1], 0) / 2;

describe('fuseRoomScan (synthetic 360° scan, 4 x 5 m room, 2.5 m ceiling)', () => {
  it('3 pitch rings x 10 yaw steps: dimensions within 5 %, wall angle, ceiling, per-frame depth', () => {
    const worldYaw = 17 * D;
    const s = makeScan({ worldYaw, noise: 0.003, bend: 0.015, blur: 1, rotNoiseDeg: 0.5 });
    expect(s.frames.length).toBe(30);
    const t0 = performance.now();
    const res = fuseRoomScan(s.frames, { cameraHeight: 1.45 });
    const ms = performance.now() - t0;
    const errs = depthErrors(s, res);
    const dims = [res.dimensions.width, res.dimensions.length].sort((a, b) => a - b);
    console.log(
      `fuseRoomScan 30 frames ${s.frames[0].raw.width}x${s.frames[0].raw.height}: ${ms.toFixed(0)} ms, ${res.points.length / 3} points; dims ${dims[0].toFixed(3)} x ${dims[1].toFixed(3)} (truth 4 x 5), ceiling ${res.ceilingHeight.toFixed(3)} (2.5), wallAngle ${(res.wallAngle / D).toFixed(2)}° (truth -17), ` +
        `polygon ${res.floorPolygon.length} vertices area ${polyArea(res.floorPolygon).toFixed(2)} m² (20), overlap rms ${(res.overlapRms * 100).toFixed(2)}%, per-frame median depth err: floor ring ${(Math.max(...errs.slice(0, 10)) * 100).toFixed(1)}% level ring ${(Math.max(...errs.slice(10, 20)) * 100).toFixed(1)}% ceiling ring ${(Math.max(...errs.slice(20)) * 100).toFixed(1)}% (max of ring)`,
    );
    expect(res.frameIds.length).toBe(30);
    expect(res.droppedFrameIds.length).toBe(0);
    expect(res.ceilingDetected).toBe(true);
    expect(Math.abs(res.ceilingHeight - 2.5) / 2.5).toBeLessThan(0.04);
    expect(Math.abs(dims[0] - 4) / 4).toBeLessThan(0.05);
    expect(Math.abs(dims[1] - 5) / 5).toBeLessThan(0.05);
    expect(res.dimensions.height).toBe(res.ceilingHeight);
    // walls axis aligned after rotating by wallAngle: wallAngle = -worldYaw (mod 90°)
    let dAng = (res.wallAngle + worldYaw) / D;
    dAng = ((((dAng + 45) % 90) + 90) % 90) - 45;
    expect(Math.abs(dAng)).toBeLessThan(1.5);
    // polygon: CCW, area close to the 20 m² room (furniture against walls may bite a little)
    const area = polyArea(res.floorPolygon);
    expect(area).toBeGreaterThan(20 * 0.85);
    expect(area).toBeLessThan(20 * 1.06);
    expect(res.floorPolygon.length).toBeLessThanOrEqual(16);
    // every frame, including the ones that never see the floor, is metrically calibrated
    for (const e of errs) expect(e).toBeLessThan(0.06);
    // cloud sanity: inside the room (with slack), colours present, capped
    expect(res.points.length / 3).toBeLessThanOrEqual(400000);
    expect(res.points.length / 3).toBeGreaterThan(20000);
    expect(res.colors.length).toBe(res.points.length);
    let below = 0, above = 0;
    for (let i = 1; i < res.points.length; i += 3) {
      if (res.points[i] < -0.12) below++;
      if (res.points[i] > 2.62) above++;
    }
    expect(below / (res.points.length / 3)).toBeLessThan(0.01);
    expect(above / (res.points.length / 3)).toBeLessThan(0.01);
  }, 30000);

  it('known ceiling height rescales everything; maxPoints is honoured', () => {
    const s = makeScan({ noise: 0.002, bend: 0.01, blur: 1 });
    // camera height assumed wrong on purpose (truth 1.45): ceiling reference fixes the scale
    const res = fuseRoomScan(s.frames, { cameraHeight: 1.8, ceilingHeight: 2.5, maxPoints: 20000 });
    const dims = [res.dimensions.width, res.dimensions.length].sort((a, b) => a - b);
    console.log(`with ceiling reference: camera height ${res.cameraHeight.toFixed(3)} (1.45), dims ${dims[0].toFixed(3)} x ${dims[1].toFixed(3)}, ${res.points.length / 3} points`);
    expect(res.ceilingHeight).toBe(2.5);
    expect(Math.abs(res.cameraHeight - 1.45) / 1.45).toBeLessThan(0.04);
    expect(Math.abs(dims[0] - 4) / 4).toBeLessThan(0.05);
    expect(Math.abs(dims[1] - 5) / 5).toBeLessThan(0.05);
    expect(res.points.length / 3).toBeLessThanOrEqual(20000);
    expect(res.calibrations[s.frames[0].id].scaleSource).toBe('reference-measurement');
    expect(res.calibrations[s.frames[0].id].cameraHeight).toBeCloseTo(res.cameraHeight, 9);
    const errs = depthErrors(s, res);
    for (const e of errs) expect(e).toBeLessThan(0.06);
  }, 30000);

  it("kind 'metric' frames: shared camera height from the model (median), rings 2 only", () => {
    const s = makeScan({ pitches: [30, -5], yawSteps: 8 });
    // a metric model with 8 % scale error and per-frame scale jitter of ±3 %
    const rng = makeRng(5);
    s.frames.forEach((f, i) => {
      const sc = 1.08 * (1 + (rng() - 0.5) * 0.06);
      f.raw = { width: f.raw.width, height: f.raw.height, kind: 'metric', data: s.truthDepth[i].map((z) => z * sc) };
    });
    const res = fuseRoomScan(s.frames);
    const dims = [res.dimensions.width, res.dimensions.length].sort((a, b) => a - b);
    console.log(`metric frames: camera height ${res.cameraHeight.toFixed(3)} (1.45*1.08=1.566), dims ${dims[0].toFixed(3)} x ${dims[1].toFixed(3)} (4.32 x 5.4)`);
    expect(res.calibrations.f0.scaleSource).toBe('metric-model');
    expect(Math.abs(res.cameraHeight - 1.566) / 1.566).toBeLessThan(0.04);
    expect(Math.abs(dims[0] - 4.32) / 4.32).toBeLessThan(0.06);
    expect(Math.abs(dims[1] - 5.4) / 5.4).toBeLessThan(0.06);
    // user height overrides the model's scale
    const res2 = fuseRoomScan(s.frames, { cameraHeight: 1.45 });
    const d2 = [res2.dimensions.width, res2.dimensions.length].sort((a, b) => a - b);
    expect(Math.abs(d2[0] - 4) / 4).toBeLessThan(0.05);
    expect(Math.abs(d2[1] - 5) / 5).toBeLessThan(0.05);
  }, 30000);

  it('runtime at full network resolution (30 frames of 392x518)', () => {
    const s = makeScan({ w: 392, hgt: 518, noise: 0.003, bend: 0.015, blur: 1 });
    const t0 = performance.now();
    const res = fuseRoomScan(s.frames, { cameraHeight: 1.45 });
    const ms = performance.now() - t0;
    const dims = [res.dimensions.width, res.dimensions.length].sort((a, b) => a - b);
    console.log(`fuseRoomScan 30 frames 392x518: ${ms.toFixed(0)} ms, ${res.points.length / 3} points, dims ${dims[0].toFixed(3)} x ${dims[1].toFixed(3)}, ceiling ${res.ceilingHeight.toFixed(3)}`);
    expect(ms).toBeLessThan(6000);
    expect(Math.abs(dims[0] - 4) / 4).toBeLessThan(0.05);
    expect(Math.abs(dims[1] - 5) / 5).toBeLessThan(0.05);
  }, 60000);

  it('degenerate inputs: empty scan, single frame', () => {
    const empty = fuseRoomScan([]);
    expect(empty.points.length).toBe(0);
    expect(empty.frameIds).toEqual([]);
    const s = makeScan({ pitches: [30], yawSteps: 1 });
    const one = fuseRoomScan(s.frames);
    expect(one.frameIds).toEqual(['f0']);
    expect(one.points.length).toBeGreaterThan(0);
    expect(one.floorPolygon.length).toBeGreaterThanOrEqual(3);
  });
});
