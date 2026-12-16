import { describe, expect, it } from 'vitest';
import type { DepthCalibration, Vec3 } from '../core/types';
import {
  camToWorld, defaultIntrinsics, floorDepthAt, mulMat3Vec, pitchFromUp, project, rayFloorHit, rollFromUp,
  scaleIntrinsics, unproject, upFromPitchRoll, worldFromCamRotation, worldToCam,
} from './index';

const D = Math.PI / 180;
const calib = (up: Vec3, h = 1.5): DepthCalibration => ({ kind: 'relative-disparity', a: 1, b: 0, upCam: up, cameraHeight: h, floorConfidence: 1, scaleSource: 'user-height' });

describe('camera model', () => {
  it('default intrinsics: 26 mm equivalent on the diagonal', () => {
    const k = defaultIntrinsics(4000, 3000);
    expect(k.fx).toBeCloseTo((5000 * 26) / 43.2666, 3);
    expect(k.cx).toBe(2000);
    expect(k.cy).toBe(1500);
    // diagonal FOV of a 26 mm lens ≈ 79.5°
    expect((2 * Math.atan(2500 / k.fx)) / D).toBeCloseTo(79.5, 0);
    expect(defaultIntrinsics(4000, 3000, 13).fx).toBeCloseTo(k.fx / 2, 6);
    expect(defaultIntrinsics(4000, 3000, 26, 2).fx).toBeCloseTo(k.fx * 2, 6);
    const s = scaleIntrinsics(k, 400, 300);
    expect(s.fx).toBeCloseTo(k.fx / 10, 6);
    expect(s.cy).toBeCloseTo(150, 6);
  });

  it('level camera: up = (0,-1,0), forward -> world -Z, right -> world +X', () => {
    const R = worldFromCamRotation([0, -1, 0]);
    expect(mulMat3Vec(R, [0, 0, 1])).toEqual([0, 0, -1].map((v) => expect.closeTo(v, 9)));
    expect(mulMat3Vec(R, [1, 0, 0])).toEqual([1, 0, 0].map((v) => expect.closeTo(v, 9)));
    expect(mulMat3Vec(R, [0, 1, 0])).toEqual([0, -1, 0].map((v) => expect.closeTo(v, 9)));
  });

  it('pitch / roll round trip and rotation is orthonormal, right handed', () => {
    for (const [p, r] of [[20, 0], [-15, 5], [60, -7], [0, 3], [89, 0], [90, 0], [-90, 0]] as const) {
      const up = upFromPitchRoll(p * D, r * D);
      expect(pitchFromUp(up) / D).toBeCloseTo(p, 5);
      if (Math.abs(p) < 89) expect(rollFromUp(up) / D).toBeCloseTo(r, 5);
      const R = worldFromCamRotation(up);
      // R * up = +Y
      const y = mulMat3Vec(R, up);
      expect(y[0]).toBeCloseTo(0, 9);
      expect(y[1]).toBeCloseTo(1, 9);
      expect(y[2]).toBeCloseTo(0, 9);
      const det =
        R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
      expect(det).toBeCloseTo(1, 9);
      // forward has no world X component (heading convention)
      if (Math.abs(p) < 89) expect(mulMat3Vec(R, [0, 0, 1])[0]).toBeCloseTo(0, 9);
    }
    // looking down: forward points down in world
    expect(mulMat3Vec(worldFromCamRotation(upFromPitchRoll(30 * D, 0)), [0, 0, 1])[1]).toBeCloseTo(-0.5, 9);
  });

  it('project / unproject / world round trips; floor ray', () => {
    const k = defaultIntrinsics(1200, 900);
    const c = calib(upFromPitchRoll(25 * D, 4 * D), 1.4);
    const p = unproject(700, 650, 2.5, k);
    const [u, v, z] = project(p, k);
    expect(u).toBeCloseTo(700, 6);
    expect(v).toBeCloseTo(650, 6);
    expect(z).toBeCloseTo(2.5, 9);
    const w = camToWorld(p, c);
    const back = worldToCam(w, c);
    for (let i = 0; i < 3; i++) expect(back[i]).toBeCloseTo(p[i], 9);
    expect(camToWorld([0, 0, 0], c)).toEqual([0, 1.4, 0]);
    // floor hit: unprojecting at the floor depth lands on y = 0
    const zf = floorDepthAt(700, 650, k, c);
    expect(camToWorld(unproject(700, 650, zf, k), c)[1]).toBeCloseTo(0, 9);
    const hit = rayFloorHit(700, 650, k, c)!;
    expect(hit[1]).toBe(0);
    expect(hit[2]).toBeLessThan(0); // in front of the camera = -Z
    // above the horizon
    expect(rayFloorHit(600, 10, k, calib(upFromPitchRoll(-10 * D, 0)))).toBeNull();
    expect(floorDepthAt(600, 10, k, calib(upFromPitchRoll(-10 * D, 0)))).toBe(Infinity);
  });
});
