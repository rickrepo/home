/**
 * Synthetic ground truth for tests: a tiny ray-caster for a box room with axis-aligned box
 * furniture, plus a model of what a monocular depth network would output for it
 * (affine-invariant disparity with noise, low-frequency bending and edge blur).
 * Test helper only — not exported from the geometry index.
 */
import type { FloatImage, Intrinsics, RawDepth, Vec3 } from '../../core/types';
import { mulMat3, upFromPitchRoll, worldFromCamRotation } from '../camera';
import { makeRng } from '../sampling';

export interface Box { min: Vec3; max: Vec3 }
export interface SynthScene {
  /** Interior of the room; floor at room.min[1] (use 0). */
  room: Box;
  boxes: Box[];
}
export interface SynthRender {
  /** True z-depth (metres). */
  depth: FloatImage;
  /** 0 floor, 1 ceiling, 2 wall, 10+i = box i. */
  id: Int16Array;
  color: { width: number; height: number; data: Uint8ClampedArray };
}

/** Rotation about world +Y: x' = c x + s z, z' = -s x + c z. */
export function rotY(angle: number): number[] {
  const c = Math.cos(angle), s = Math.sin(angle);
  return [c, 0, s, 0, 1, 0, -s, 0, c];
}
/** Camera-to-world rotation for a heading (yaw about +Y, 0 = looking along -Z), pitch (+ = down) and roll. */
export function cameraRotation(yaw: number, pitch: number, roll = 0): number[] {
  return mulMat3(rotY(yaw), worldFromCamRotation(upFromPitchRoll(pitch, roll)));
}

export function renderScene(scene: SynthScene, camPos: Vec3, R: number[], k: Intrinsics): SynthRender {
  const W = k.width, H = k.height;
  const depth = new Float32Array(W * H);
  const id = new Int16Array(W * H);
  const col = new Uint8ClampedArray(W * H * 4);
  const rm = scene.room;
  const o = camPos;
  for (let v = 0; v < H; v++) {
    const ry = (v + 0.5 - k.cy) / k.fy;
    for (let u = 0; u < W; u++) {
      const rx = (u + 0.5 - k.cx) / k.fx;
      const dx = R[0] * rx + R[1] * ry + R[2];
      const dy = R[3] * rx + R[4] * ry + R[5];
      const dz = R[6] * rx + R[7] * ry + R[8];
      // room: exit distance
      const tx = dx > 0 ? (rm.max[0] - o[0]) / dx : dx < 0 ? (rm.min[0] - o[0]) / dx : Infinity;
      const ty = dy > 0 ? (rm.max[1] - o[1]) / dy : dy < 0 ? (rm.min[1] - o[1]) / dy : Infinity;
      const tz = dz > 0 ? (rm.max[2] - o[2]) / dz : dz < 0 ? (rm.min[2] - o[2]) / dz : Infinity;
      let t = Math.min(tx, ty, tz);
      let which = t === ty ? (dy < 0 ? 0 : 1) : 2;
      let shade = which === 0 ? 150 : which === 1 ? 235 : t === tx ? 200 : 180;
      for (let b = 0; b < scene.boxes.length; b++) {
        const bx = scene.boxes[b];
        let t0 = 0, t1 = t, ax = -1;
        const dd = [dx, dy, dz];
        let hit = true;
        for (let a = 0; a < 3; a++) {
          if (Math.abs(dd[a]) < 1e-12) {
            if (o[a] < bx.min[a] || o[a] > bx.max[a]) { hit = false; break; }
            continue;
          }
          let ta = (bx.min[a] - o[a]) / dd[a];
          let tb = (bx.max[a] - o[a]) / dd[a];
          if (ta > tb) { const s = ta; ta = tb; tb = s; }
          if (ta > t0) { t0 = ta; ax = a; }
          if (tb < t1) t1 = tb;
          if (t0 > t1) { hit = false; break; }
        }
        if (hit && ax >= 0 && t0 < t) {
          t = t0;
          which = 10 + b;
          shade = 60 + ((b * 53) % 120) + ax * 25;
        }
      }
      const i = v * W + u;
      depth[i] = t;
      id[i] = which;
      // a little texture so colours are not flat
      const px = o[0] + dx * t, pz = o[2] + dz * t, py = o[1] + dy * t;
      const chk = (Math.floor(px * 2) + Math.floor(pz * 2) + Math.floor(py * 2)) & 1 ? 12 : 0;
      col[i * 4] = shade + chk;
      col[i * 4 + 1] = which >= 10 ? shade * 0.8 : shade + chk;
      col[i * 4 + 2] = which === 0 ? shade * 0.7 : shade;
      col[i * 4 + 3] = 255;
    }
  }
  return { depth: { width: W, height: H, data: depth }, id, color: { width: W, height: H, data: col } };
}

export interface DisparityOpts {
  a: number;
  b: number;
  /** Gaussian noise sigma as a fraction of the raw range. */
  noise?: number;
  /** Amplitude of smooth multiplicative distortion of the disparity (e.g. 0.02 = ±2 %). */
  bend?: number;
  /** Box blur radius in pixels (mixes depths across silhouettes like a network does). */
  blur?: number;
  seed?: number;
}

/** raw = (1/z - b) / a, then distortion, blur and noise. */
export function toDisparity(depth: FloatImage, o: DisparityOpts): RawDepth {
  const W = depth.width, H = depth.height, n = W * H;
  const rng = makeRng(o.seed ?? 1);
  let out = new Float32Array(n);
  let mn = Infinity, mx = -Infinity;
  const bend = o.bend ?? 0;
  const p1 = rng() * 6.28, p2 = rng() * 6.28, p3 = rng() * 6.28;
  const f1 = 0.6 + rng() * 0.5, f2 = 0.5 + rng() * 0.6;
  for (let v = 0; v < H; v++)
    for (let u = 0; u < W; u++) {
      const i = v * W + u;
      const nx = u / W, ny = v / H;
      const e = bend
        ? bend * (0.5 * Math.sin(6.28 * (f1 * nx + 0.35 * ny) + p1) + 0.3 * Math.sin(6.28 * (f2 * ny - 0.3 * nx) + p2) + 0.2 * Math.sin(6.28 * (nx + ny) * 1.3 + p3))
        : 0;
      const r = ((1 / depth.data[i]) * (1 + e) - o.b) / o.a;
      out[i] = r;
      if (r < mn) mn = r;
      if (r > mx) mx = r;
    }
  const blur = o.blur ?? 0;
  if (blur > 0) {
    const tmp = new Float32Array(n);
    for (let pass = 0; pass < 2; pass++) {
      // horizontal
      for (let v = 0; v < H; v++)
        for (let u = 0; u < W; u++) {
          let s = 0, c = 0;
          for (let d = -blur; d <= blur; d++) {
            const uu = u + d;
            if (uu < 0 || uu >= W) continue;
            s += out[v * W + uu];
            c++;
          }
          tmp[v * W + u] = s / c;
        }
      for (let v = 0; v < H; v++)
        for (let u = 0; u < W; u++) {
          let s = 0, c = 0;
          for (let d = -blur; d <= blur; d++) {
            const vv = v + d;
            if (vv < 0 || vv >= H) continue;
            s += tmp[vv * W + u];
            c++;
          }
          out[v * W + u] = s / c;
        }
      if (pass === 0) break; // one separable box pass
    }
  }
  const noise = (o.noise ?? 0) * (mx - mn);
  if (noise > 0)
    for (let i = 0; i < n; i++) {
      const g = Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(6.2831853 * rng());
      out[i] += g * noise;
    }
  return { width: W, height: H, data: out, kind: 'relative-disparity' };
}

/** A furnished 4 x 5 m room, 2.5 m ceiling, centred on the origin in XZ. */
export function demoScene(): SynthScene {
  return {
    room: { min: [-2, 0, -2.5], max: [2, 2.5, 2.5] },
    boxes: [
      { min: [-1.9, 0, -2.4], max: [-0.3, 0.75, -1.6] }, // sofa-ish against the far wall
      { min: [0.9, 0, -1.2], max: [1.6, 0.45, -0.3] }, // coffee table
      { min: [1.3, 0, -2.45], max: [1.95, 1.9, -1.9] }, // wardrobe in the corner
      { min: [-1.95, 0, 0.8], max: [-1.4, 1.0, 2.0] }, // sideboard
    ],
  };
}
