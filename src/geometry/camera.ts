/**
 * Camera model helpers: intrinsics, gravity alignment, projection, floor rays.
 *
 * Conventions (see core/types.ts): camera frame is OpenCV (+X right, +Y down, +Z forward),
 * world is gravity aligned (+Y up, floor y = 0), `upCam` is world-up in the camera frame.
 * Pixel centre of pixel (i,j) is (i+0.5, j+0.5).
 */
import type { DepthCalibration, Intrinsics, Vec3 } from '../core/types';

/** Diagonal of a 35 mm "full frame" (36 x 24 mm) in mm. */
export const FULL_FRAME_DIAGONAL = 43.2666;

/**
 * Intrinsics guess for a phone camera: 35mm-equivalent focal length (default 26 for the
 * main wide lens; 13 ultra-wide) defined on the 43.27 mm diagonal, times zoom.
 * Principal point at the image centre, square pixels.
 */
export function defaultIntrinsics(width: number, height: number, focal35 = 26, zoom = 1): Intrinsics {
  const f = (Math.hypot(width, height) * focal35 * zoom) / FULL_FRAME_DIAGONAL;
  return { width, height, fx: f, fy: f, cx: width / 2, cy: height / 2 };
}

/** Same camera, resampled image (no crop). */
export function scaleIntrinsics(k: Intrinsics, width: number, height: number): Intrinsics {
  const sx = width / k.width;
  const sy = height / k.height;
  return { width, height, fx: k.fx * sx, fy: k.fy * sy, cx: k.cx * sx, cy: k.cy * sy };
}

export function normalize(v: Vec3): Vec3 {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}
export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
/** Row-major 3x3 times vector. */
export function mulMat3Vec(m: ArrayLike<number>, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}
/** Row-major 3x3 transposed times vector. */
export function mulMat3TVec(m: ArrayLike<number>, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
    m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
    m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
  ];
}
export function mulMat3(a: ArrayLike<number>, b: ArrayLike<number>): number[] {
  const o = new Array<number>(9);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}
export function transposeMat3(m: ArrayLike<number>): number[] {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

/**
 * Row-major 3x3 R with P_world = R * P_cam (+ (0,cameraHeight,0)). World up = +Y.
 * Yaw convention: the camera's forward axis projected on the floor maps to world -Z and
 * camera right maps to world +X (as close as possible). When the camera looks straight
 * up/down, the image "up" direction is used for the heading instead.
 */
export function worldFromCamRotation(upCam: Vec3): number[] {
  const u = normalize(upCam);
  // forward projected on the horizontal plane (in camera coordinates)
  let f: Vec3 = [-u[2] * u[0], -u[2] * u[1], 1 - u[2] * u[2]];
  let n = Math.hypot(f[0], f[1], f[2]);
  if (n < 1e-4) {
    // looking straight down (u.z<0) -> heading = image up (-Y); straight up -> image down (+Y)
    const s = u[2] < 0 ? -1 : 1;
    f = [-s * u[1] * u[0], s * (1 - u[1] * u[1]), -s * u[1] * u[2]];
    n = Math.hypot(f[0], f[1], f[2]);
  }
  const zAxis: Vec3 = [-f[0] / n, -f[1] / n, -f[2] / n]; // world +Z expressed in cam
  const xAxis = cross(u, zAxis); // world +X = Y x Z
  return [xAxis[0], xAxis[1], xAxis[2], u[0], u[1], u[2], zAxis[0], zAxis[1], zAxis[2]];
}

/** Angle (radians) the optical axis points below the horizon (positive = looking down). */
export function pitchFromUp(upCam: Vec3): number {
  const u = normalize(upCam);
  return Math.asin(Math.max(-1, Math.min(1, -u[2])));
}
/**
 * Roll (radians) about the optical axis. 0 for an upright camera; positive when world-up
 * leans towards image-right (the horizon appears rotated clockwise in the image).
 */
export function rollFromUp(upCam: Vec3): number {
  return Math.atan2(upCam[0], -upCam[1]);
}
/** Inverse of pitchFromUp / rollFromUp. */
export function upFromPitchRoll(pitch: number, roll: number): Vec3 {
  const c = Math.cos(pitch);
  return [Math.sin(roll) * c, -Math.cos(roll) * c, -Math.sin(pitch)];
}

/** Camera-frame point of pixel (u,v) at z-depth z. */
export function unproject(u: number, v: number, z: number, k: Intrinsics): Vec3 {
  return [((u - k.cx) / k.fx) * z, ((v - k.cy) / k.fy) * z, z];
}
/** Returns [u, v, z]. Points behind the camera (z <= 0) give non-finite/meaningless u,v: check z. */
export function project(pCam: Vec3, k: Intrinsics): [number, number, number] {
  const z = pCam[2];
  return [(k.fx * pCam[0]) / z + k.cx, (k.fy * pCam[1]) / z + k.cy, z];
}

const rotCache = new WeakMap<object, { key: string; r: number[] }>();
function rotationOf(calib: DepthCalibration): number[] {
  const u = calib.upCam;
  const key = u[0] + ',' + u[1] + ',' + u[2];
  const c = rotCache.get(calib);
  if (c && c.key === key) return c.r;
  const r = worldFromCamRotation(u);
  rotCache.set(calib, { key, r });
  return r;
}

export function camToWorld(p: Vec3, calib: DepthCalibration): Vec3 {
  const w = mulMat3Vec(rotationOf(calib), p);
  w[1] += calib.cameraHeight;
  return w;
}
export function worldToCam(p: Vec3, calib: DepthCalibration): Vec3 {
  return mulMat3TVec(rotationOf(calib), [p[0], p[1] - calib.cameraHeight, p[2]]);
}

/** z-depth of the floor plane along the pixel's ray (Infinity at/above the horizon). */
export function floorDepthAt(u: number, v: number, k: Intrinsics, calib: DepthCalibration): number {
  const up = calib.upCam;
  const s = up[0] * ((u - k.cx) / k.fx) + up[1] * ((v - k.cy) / k.fy) + up[2];
  if (s > -1e-6) return Infinity;
  return -calib.cameraHeight / s;
}

/** Intersect the pixel ray with the floor plane y=0. Null if the ray points at/above the horizon. */
export function rayFloorHit(u: number, v: number, k: Intrinsics, calib: DepthCalibration): Vec3 | null {
  const z = floorDepthAt(u, v, k, calib);
  if (!isFinite(z)) return null;
  const w = camToWorld(unproject(u, v, z, k), calib);
  w[1] = 0;
  return w;
}

/** Image row/column of the horizon at pixel column u (v such that the ray is horizontal), or NaN. */
export function horizonRowAt(u: number, k: Intrinsics, upCam: Vec3): number {
  if (Math.abs(upCam[1]) < 1e-9) return NaN;
  const y = -(upCam[0] * ((u - k.cx) / k.fx) + upCam[2]) / upCam[1];
  return y * k.fy + k.cy;
}
