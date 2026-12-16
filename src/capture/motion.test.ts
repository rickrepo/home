import { describe, expect, it } from 'vitest';
import {
  attitudeFromEuler, attitudeFromQuaternion, deviceMatrixFromEuler, rotationAngleBetween, viewAngles,
} from './motion';

const D = Math.PI / 180;
const close = (a: ArrayLike<number>, b: ArrayLike<number>, eps = 1e-9) => {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(eps);
};
const mulT = (R: number[], v: number[]) => [0, 1, 2].map((c) => R[c] * v[0] + R[3 + c] * v[1] + R[6 + c] * v[2]);   // Rᵀ v
const col = (R: number[], c: number) => [R[c], R[3 + c], R[6 + c]];
const det = (m: number[]) =>
  m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
const isRotation = (R: number[]) => {
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    const d = R[i * 3] * R[j * 3] + R[i * 3 + 1] * R[j * 3 + 1] + R[i * 3 + 2] * R[j * 3 + 2];
    expect(Math.abs(d - (i === j ? 1 : 0))).toBeLessThan(1e-9);
  }
  expect(Math.abs(det(R) - 1)).toBeLessThan(1e-9);
};
/** Rotate v about world +Y by angle a (right-handed: counter-clockwise seen from above). */
const rotY = (a: number, v: number[]) => [Math.cos(a) * v[0] + Math.sin(a) * v[2], v[1], -Math.sin(a) * v[0] + Math.cos(a) * v[2]];

/** Independent ground truth: device→earth matrix from explicit physical device axes (earth: E,N,U), → Euler is avoided entirely. */
function attitudeFromAxes(xE: number[], yE: number[], zE: number[], screenAngle: number) {
  // camera axes in device coords
  const t = screenAngle * D, c = Math.cos(t), s = Math.sin(t);
  const dev2earth = (v: number[]) => [0, 1, 2].map((i) => xE[i] * v[0] + yE[i] * v[1] + zE[i] * v[2]);
  const e2w = (v: number[]) => [v[0], v[2], -v[1]];
  const X = e2w(dev2earth([c, -s, 0])), Y = e2w(dev2earth([-s, -c, 0])), Z = e2w(dev2earth([0, 0, -1]));
  return [X[0], Y[0], Z[0], X[1], Y[1], Z[1], X[2], Y[2], Z[2]];
}

describe('attitudeFromEuler', () => {
  it('upright portrait facing the horizon → up is image-up', () => {
    for (const alpha of [0, 37, 180, 271]) {
      const { upCam, rotation } = attitudeFromEuler(alpha, 90, 0, 0);
      close(upCam, [0, -1, 0]);
      expect(Math.abs(viewAngles(rotation).pitch)).toBeLessThan(1e-9);
    }
  });

  it('flat, screen up → camera looks straight down, up is opposite the optical axis', () => {
    const { upCam, rotation } = attitudeFromEuler(0, 0, 0, 0);
    close(upCam, [0, 0, -1]);
    close(col(rotation, 2), [0, -1, 0]);                      // forward = world down
    close(col(rotation, 0), [1, 0, 0]);                       // image right = east
    close(col(rotation, 1), [0, 0, 1]);                       // image down = south (= world +z); top of phone points north
  });

  it('flat, screen down (beta=180) → camera looks straight up', () => {
    close(attitudeFromEuler(0, 180, 0, 0).upCam, [0, 0, 1]);
  });

  it('tilted 30° down from upright (beta=60)', () => {
    const { upCam, rotation } = attitudeFromEuler(123, 60, 0, 0);
    close(upCam, [0, -Math.cos(30 * D), -Math.sin(30 * D)]);
    expect(viewAngles(rotation).pitch).toBeCloseTo(-30 * D, 9);
  });

  it('tilted 20° up past upright (beta=110)', () => {
    const { upCam, rotation } = attitudeFromEuler(10, 110, 0, 0);
    close(upCam, [0, -Math.cos(20 * D), Math.sin(20 * D)]);
    expect(viewAngles(rotation).pitch).toBeCloseTo(20 * D, 9);
  });

  it('level landscape, both ways, with the matching screen angle → up is image-up', () => {
    // screen angle 90: phone turned counter-clockwise, device +x points up  ⇒ gamma = −90
    close(attitudeFromEuler(0, 0, -90, 90).upCam, [0, -1, 0]);
    // screen angle 270: phone turned clockwise, device −x points up ⇒ gamma = +90
    close(attitudeFromEuler(0, 0, 90, 270).upCam, [0, -1, 0]);
    // Near-gimbal representations browsers actually emit in landscape
    close(attitudeFromEuler(200, 0.001, -89.999, 90).upCam, [0, -1, 0], 1e-4);
    close(attitudeFromEuler(15, 179.999, 89.999, 90).upCam, [0, -1, 0], 1e-4);
    for (const [g, ang] of [[-90, 90], [90, 270]] as const) {
      expect(Math.abs(viewAngles(attitudeFromEuler(40, 0, g, ang).rotation).pitch)).toBeLessThan(1e-9);
    }
  });

  it('landscape tilted down 25° keeps up in the image Y-Z plane', () => {
    // Build physically: angle 90 → device x = up tilted, camera forward = −z pitched 25° below horizon, facing north.
    const p = 25 * D;
    const fwd = [0, Math.cos(p), -Math.sin(p)];              // earth ENU
    const upish = [0, Math.sin(p), Math.cos(p)];             // image up
    const right = [1, 0, 0];                                 // image right = east
    // angle 90: image right = −y_dev, image up = +x_dev, forward = −z_dev
    const R = attitudeFromAxes(upish, right.map((v) => -v), fwd.map((v) => -v), 90);
    close(mulT(R, [0, 1, 0]), [0, -Math.cos(p), -Math.sin(p)]);
    // The same pose through Euler angles: x_dev=(0,sin p,cos p): −cB sG = cos p, … gamma=−90 is singular-free here:
    // R = Rz(a)Rx(b)Ry(g) with b=0,g=−(90−p)… verify numerically by brute force instead of algebra.
    let best = Infinity, bestE = [0, 0, 0];
    for (let a = 0; a < 360; a += 90) for (const b of [0, 180]) for (const g of [-65, 65, -115, 115]) {
      const M = deviceMatrixFromEuler(a, b, g);
      const err = Math.hypot(M[0] - upish[0], M[3] - upish[1], M[6] - upish[2]) + Math.hypot(M[2] + fwd[0], M[5] + fwd[1], M[8] + fwd[2]);
      if (err < best) { best = err; bestE = [a, b, g]; }
    }
    expect(best).toBeLessThan(1e-9);
    close(attitudeFromEuler(bestE[0], bestE[1], bestE[2], 90).rotation, R);
  });

  it('upside-down portrait (screen angle 180)', () => {
    close(attitudeFromEuler(0, -90, 0, 180).upCam, [0, -1, 0]);
  });

  it('orientation-locked portrait UI while the phone is physically in landscape → up is image-left/right', () => {
    close(attitudeFromEuler(0, 0, -90, 0).upCam, [1, 0, 0]);   // device +x is up, image right = device +x
    close(attitudeFromEuler(0, 0, 90, 0).upCam, [-1, 0, 0]);
  });

  it('rotation is a proper rotation and Rᵀ·(0,1,0) == upCam, everywhere', () => {
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    for (let i = 0; i < 500; i++) {
      const a = rnd() * 360, b = rnd() * 360 - 180, g = rnd() * 180 - 90, ang = [0, 90, 180, 270][i % 4];
      const { upCam, rotation } = attitudeFromEuler(a, b, g, ang);
      isRotation(rotation);
      close(mulT(rotation, [0, 1, 0]), upCam);
      expect(Math.hypot(upCam[0], upCam[1], upCam[2])).toBeCloseTo(1, 9);
    }
  });

  it('matches an independent axis-based construction', () => {
    // Upright portrait facing east: device x = south, y = up, z (out of screen) = west.
    const R = attitudeFromAxes([0, -1, 0], [0, 0, 1], [-1, 0, 0], 0);
    close(col(R, 2), [1, 0, 0]);                              // forward = east = world +x
    // Euler for this pose: alpha = −90 (i.e. 270), beta = 90.
    close(attitudeFromEuler(270, 90, 0, 0).rotation, R);
    expect(viewAngles(R).yaw).toBeCloseTo(Math.PI / 2, 9);    // east = +90° = to the right of north
  });

  it('yaw: increasing alpha rotates forward counter-clockwise about world up (viewAngles yaw decreases), consistently for all poses', () => {
    for (const [b, g, ang] of [[90, 0, 0], [60, 0, 0], [120, 5, 0], [0, -90, 90], [10, 80, 270], [75, -20, 0]] as const) {
      const f0 = col(attitudeFromEuler(0, b, g, ang).rotation, 2);
      const u0 = attitudeFromEuler(0, b, g, ang).upCam;
      for (const da of [1, 30, 90, 200]) {
        const r = attitudeFromEuler(da, b, g, ang);
        close(col(r.rotation, 2), rotY(da * D, f0));
        close(r.upCam, u0);                                   // yaw never changes gravity in the camera frame
      }
    }
    const y0 = viewAngles(attitudeFromEuler(10, 80, 0, 0).rotation).yaw;
    const y1 = viewAngles(attitudeFromEuler(25, 80, 0, 0).rotation).yaw;
    expect(y1 - y0).toBeCloseTo(-15 * D, 9);                  // alpha is CCW-positive, our yaw is turn-right-positive
  });

  it('is continuous through the beta=90 gimbal lock (only alpha+gamma matters there)', () => {
    // At beta=90, (alpha, gamma) and (alpha+d, gamma−d)… describe the same pose: R depends on alpha+gamma only.
    const a = attitudeFromEuler(30, 90, 10, 0).rotation;
    const b = attitudeFromEuler(100, 90, -60, 0).rotation;
    close(a, b);
    // Wildly different Euler triples just either side of the singularity are nearly the same rotation.
    const c = attitudeFromEuler(30, 89.99, 10, 0).rotation;
    const d = attitudeFromEuler(100, 90.01, -60, 0).rotation;
    expect(rotationAngleBetween(c, d)).toBeLessThan(0.001);
    // Sweeping pitch through upright with roll 0: pitch is monotonic, no jump.
    let prev = -Infinity;
    for (let beta = 80; beta <= 100; beta += 0.5) {
      const p = viewAngles(attitudeFromEuler(42, beta, 0, 0).rotation).pitch;
      expect(p).toBeGreaterThan(prev);
      prev = p;
    }
  });

  it('roll: lowering the right edge (gamma > 0) tips world-up towards image-left', () => {
    const { upCam } = attitudeFromEuler(0, 45, 20, 0);
    const cB = Math.cos(45 * D), sB = Math.sin(45 * D);
    close(upCam, [-cB * Math.sin(20 * D), -sB, -cB * Math.cos(20 * D)]);
    expect(upCam[0]).toBeLessThan(0);
    // At beta = 90 exactly, gamma is indistinguishable from yaw (gimbal lock): gravity in the camera frame is unchanged.
    close(attitudeFromEuler(0, 90, 20, 0).upCam, [0, -1, 0]);
  });
});

describe('attitudeFromQuaternion', () => {
  it('agrees with the Euler path', () => {
    // quaternion for Rz(a)Rx(b)Ry(g)
    const q = (ax: number[], ang: number) => { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; };
    const mul = (p: number[], r: number[]) => [
      p[3] * r[0] + p[0] * r[3] + p[1] * r[2] - p[2] * r[1],
      p[3] * r[1] - p[0] * r[2] + p[1] * r[3] + p[2] * r[0],
      p[3] * r[2] + p[0] * r[1] - p[1] * r[0] + p[2] * r[3],
      p[3] * r[3] - p[0] * r[0] - p[1] * r[1] - p[2] * r[2],
    ];
    for (const [a, b, g, ang] of [[10, 70, 5, 0], [200, 91, -30, 90], [300, -20, 60, 270]]) {
      const quat = mul(mul(q([0, 0, 1], a * D), q([1, 0, 0], b * D)), q([0, 1, 0], g * D));
      const e = attitudeFromEuler(a, b, g, ang), k = attitudeFromQuaternion(quat, ang);
      close(k.rotation, e.rotation);
      close(k.upCam, e.upCam);
    }
  });
});
