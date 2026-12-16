/**
 * Camera maths for the splat renderer. Conventions (core/types.ts): world +Y up, camera frame OpenCV
 * (+X right, +Y down, +Z forward), pose = camera-to-world (row-major R, centre t).
 * Matrices are column-major Float32Array(16) as WebGL expects.
 */
import type { Intrinsics, Pose, Vec3 } from '../core/walk';

/** Everything the renderer needs to draw one view. */
export interface ViewParams {
  pose: Pose;
  width: number;
  height: number;
  /** Pinhole intrinsics in pixels of width×height (ignored when `ortho` is set). */
  fx: number; fy: number; cx: number; cy: number;
  /** Orthographic: half the visible height in metres. */
  ortho?: number;
  near: number;
  far: number;
}

export function viewFromIntrinsics(pose: Pose, k: Intrinsics, near = 0.05, far = 200): ViewParams {
  return { pose, width: k.width, height: k.height, fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy, near, far };
}

export function viewFromFov(pose: Pose, fovY: number, width: number, height: number, near = 0.05, far = 200): ViewParams {
  const f = (0.5 * height) / Math.tan(0.5 * fovY);
  return { pose, width, height, fx: f, fy: f, cx: width / 2, cy: height / 2, near, far };
}

/** World → camera (OpenCV) as a column-major 4x4. */
export function viewMatrix(pose: Pose, out = new Float32Array(16)): Float32Array {
  const R = pose.R, t = pose.t;
  // rows of the view rotation are the columns of R
  for (let r = 0; r < 3; r++) {
    const a = R[r], b = R[3 + r], c = R[6 + r];
    out[r] = a; out[4 + r] = b; out[8 + r] = c;
    out[12 + r] = -(a * t[0] + b * t[1] + c * t[2]);
  }
  out[3] = 0; out[7] = 0; out[11] = 0; out[15] = 1;
  return out;
}

/** Camera (OpenCV) → clip. Image row 0 is at NDC y = +1. */
export function projMatrix(v: ViewParams, out = new Float32Array(16)): Float32Array {
  out.fill(0);
  const { near: n, far: f } = v;
  if (v.ortho !== undefined) {
    const hh = v.ortho, hw = (hh * v.width) / v.height;
    out[0] = 1 / hw; out[5] = -1 / hh;
    out[10] = 2 / (f - n); out[14] = -(f + n) / (f - n);
    out[15] = 1;
  } else {
    out[0] = (2 * v.fx) / v.width; out[5] = (-2 * v.fy) / v.height;
    out[8] = (2 * v.cx) / v.width - 1; out[9] = 1 - (2 * v.cy) / v.height;
    out[10] = (f + n) / (f - n); out[11] = 1;
    out[14] = (-2 * f * n) / (f - n);
  }
  return out;
}

export function mul4(a: Float32Array, b: Float32Array, out = new Float32Array(16)): Float32Array {
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return out;
}

/** Six inward-facing normalised planes (a,b,c,d) of a clip matrix (Gribb–Hartmann). */
export function frustumPlanes(m: Float32Array): Float32Array {
  const p = new Float32Array(24);
  const row = (i: number, k: number) => m[k * 4 + i];
  const set = (idx: number, sign: number, r: number) => {
    let a = row(3, 0) + sign * row(r, 0), b = row(3, 1) + sign * row(r, 1), c = row(3, 2) + sign * row(r, 2), d = row(3, 3) + sign * row(r, 3);
    const l = Math.hypot(a, b, c) || 1;
    a /= l; b /= l; c /= l; d /= l;
    p[idx * 4] = a; p[idx * 4 + 1] = b; p[idx * 4 + 2] = c; p[idx * 4 + 3] = d;
  };
  set(0, 1, 0); set(1, -1, 0); set(2, 1, 1); set(3, -1, 1); set(4, 1, 2); set(5, -1, 2);
  return p;
}

/** True when the AABB is entirely outside one of the planes. */
export function aabbOutside(planes: Float32Array, min: ArrayLike<number>, max: ArrayLike<number>, pad = 0): boolean {
  for (let i = 0; i < 6; i++) {
    const a = planes[i * 4], b = planes[i * 4 + 1], c = planes[i * 4 + 2], d = planes[i * 4 + 3];
    const x = a > 0 ? max[0] : min[0], y = b > 0 ? max[1] : min[1], z = c > 0 ? max[2] : min[2];
    if (a * x + b * y + c * z + d < -pad) return true;
  }
  return false;
}

/** World-space ray through a pixel (pixel coordinates of the view, origin top-left). */
export function pixelRay(v: ViewParams, px: number, py: number): { origin: Vec3; dir: Vec3 } {
  const R = v.pose.R, t = v.pose.t;
  let ox = 0, oy = 0, dx: number, dy: number, dz = 1;
  if (v.ortho !== undefined) {
    const s = (2 * v.ortho) / v.height;
    ox = (px - v.width / 2) * s; oy = (py - v.height / 2) * s; dx = 0; dy = 0;
  } else {
    dx = (px - v.cx) / v.fx; dy = (py - v.cy) / v.fy;
    const l = Math.hypot(dx, dy, 1); dx /= l; dy /= l; dz = 1 / l;
  }
  return {
    origin: [t[0] + R[0] * ox + R[1] * oy, t[1] + R[3] * ox + R[4] * oy, t[2] + R[6] * ox + R[7] * oy],
    dir: [R[0] * dx + R[1] * dy + R[2] * dz, R[3] * dx + R[4] * dy + R[5] * dz, R[6] * dx + R[7] * dy + R[8] * dz],
  };
}

/* ------------------------------ small vector / rotation helpers ------------------------------ */

export const cross = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export function normalize(a: ArrayLike<number>): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

/** Camera-to-world rotation for a camera looking along `fwd` with the image "up" as close to `up` as possible. */
export function lookRotation(fwd: ArrayLike<number>, up: ArrayLike<number> = [0, 1, 0]): number[] {
  const f = normalize(fwd);
  let r = cross(f, up);
  if (Math.hypot(r[0], r[1], r[2]) < 1e-6) r = cross(f, [0, 0, 1]);
  r = normalize(r);
  const d = cross(f, r);
  return [r[0], d[0], f[0], r[1], d[1], f[1], r[2], d[2], f[2]];
}

/** Forward vector for yaw (about +Y, 0 = +Z) and pitch (positive = up). */
export function yawPitchDir(yaw: number, pitch: number): Vec3 {
  const c = Math.cos(pitch);
  return [Math.sin(yaw) * c, Math.sin(pitch), Math.cos(yaw) * c];
}

export function rotToQuat(R: ArrayLike<number>): [number, number, number, number] {
  const m00 = R[0], m01 = R[1], m02 = R[2], m10 = R[3], m11 = R[4], m12 = R[5], m20 = R[6], m21 = R[7], m22 = R[8];
  const tr = m00 + m11 + m22;
  let x: number, y: number, z: number, w: number;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = s / 4; x = (m21 - m12) / s; y = (m02 - m20) / s; z = (m10 - m01) / s; }
  else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; w = (m21 - m12) / s; x = s / 4; y = (m01 + m10) / s; z = (m02 + m20) / s; }
  else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; w = (m02 - m20) / s; x = (m01 + m10) / s; y = s / 4; z = (m12 + m21) / s; }
  else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; w = (m10 - m01) / s; x = (m02 + m20) / s; y = (m12 + m21) / s; z = s / 4; }
  return [x, y, z, w];
}

export function quatToRot(q: ArrayLike<number>): number[] {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

export function slerp(a: ArrayLike<number>, b: ArrayLike<number>, t: number): [number, number, number, number] {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const s = d < 0 ? -1 : 1; d = Math.abs(d);
  let wa: number, wb: number;
  if (d > 0.9995) { wa = 1 - t; wb = t; }
  else { const th = Math.acos(d), sn = Math.sin(th); wa = Math.sin((1 - t) * th) / sn; wb = Math.sin(t * th) / sn; }
  wb *= s;
  const q: [number, number, number, number] = [wa * a[0] + wb * b[0], wa * a[1] + wb * b[1], wa * a[2] + wb * b[2], wa * a[3] + wb * b[3]];
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

export function interpolatePose(a: Pose, b: Pose, t: number): Pose {
  const q = slerp(rotToQuat(a.R), rotToQuat(b.R), t);
  return { R: quatToRot(q), t: [a.t[0] + (b.t[0] - a.t[0]) * t, a.t[1] + (b.t[1] - a.t[1]) * t, a.t[2] + (b.t[2] - a.t[2]) * t] };
}

export const easeInOut = (t: number): number => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
