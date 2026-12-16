/**
 * Room scan fusion: the user stands in one spot and rotates; device sensors give the camera
 * rotation per keyframe, a monocular network gives affine-invariant disparity per keyframe.
 *
 * Every frame j has its own unknown (a_j, b_j):  1/z = a_j * raw + b_j.
 *  1. Frames that see floor are calibrated against the floor plane (solveCalibration with the
 *     sensor `up` kept fixed) at a shared camera height.
 *  2. Pure rotation => the ray of pixel p in frame j is the ray R_i^T R_j r_j in frame i, and
 *        1/z_j = g * 1/z_i     with g = (R_i^T R_j r_j).z      (r_j has z = 1)
 *     so overlaps give linear equations  a_j d_j + b_j = g (a_i d_i + b_i). Frames without
 *     floor are solved from calibrated neighbours in order of overlap, then a few Gauss–Seidel
 *     sweeps over all frames (floor equations kept as anchors) make the overlaps agree.
 *  3. Fusion into a voxel-downsampled coloured world point cloud (flying pixels dropped).
 *  4. Structure: ceiling height (histogram of y), dominant wall direction (sharpness of
 *     axis projections of the wall-band points), floor outline (per-azimuth robust range,
 *     snapped to the wall directions where it fits), dimensions.
 */
import type { DepthCalibration, Intrinsics, RawDepth, RoomModel, Vec3 } from '../core/types';
import { ASSUMED_CAMERA_HEIGHT, solveCalibration } from './calibrate';
import type { CalibrationResult } from './calibrate';
import { mulMat3, scaleIntrinsics, transposeMat3 } from './camera';

export interface ScanFrame {
  /** Small RGBA copy of the frame (e.g. 256 px long side) for point colours. */
  color: { width: number; height: number; data: Uint8ClampedArray };
  raw: RawDepth;
  /** Intrinsics for the ORIGINAL frame size. */
  intrinsics: Intrinsics;
  /** Camera-to-world rotation, row-major 3x3, world +Y up (from sensors; yaw drift small). */
  rotation: number[];
  id: string;
}

export interface FuseOptions {
  /** Camera height above the floor (metres). Default: assumed 1.45 m. */
  cameraHeight?: number;
  /** Known ceiling height: everything is rescaled so the detected ceiling matches (overrides cameraHeight for scale). */
  ceilingHeight?: number;
  /** Cap on fused points (default 400 000). */
  maxPoints?: number;
  /** Voxel size in metres (default 0.035). */
  voxel?: number;
  /** Points farther than this from the scanner are dropped (default 15 m). */
  maxRange?: number;
}

export type RoomScanResult = Omit<RoomModel, 'id' | 'name' | 'createdAt'> & {
  calibrations: Record<string, DepthCalibration>;
  /** Camera height (m) at the final scale. */
  cameraHeight: number;
  /** False when no ceiling plane was found (ceilingHeight is then a guess from the highest points). */
  ceilingDetected: boolean;
  /** Ids of frames that could not be calibrated (no floor and no usable overlap); they are not fused. */
  droppedFrameIds: string[];
  /** RMS relative depth disagreement between overlapping frames after refinement (0.02 = 2 %). */
  overlapRms: number;
};

const MIN_Q = 0.03;

/* ------------------------------------------------------------------ */

interface Prep {
  frame: ScanFrame;
  R: number[];
  up: Vec3;
  /** decimated disparity-like map (1/raw for metric) */
  dw: number;
  dh: number;
  dec: Float32Array;
  k: Intrinsics; // for dec size
  dLo: number;
  /** sample grid */
  sIdx: Int32Array;
  sx: Float32Array;
  sy: Float32Array;
  sd: Float32Array;
  a: number;
  b: number;
  calibrated: boolean;
  floorCal: CalibrationResult | null;
  /** floor anchor equations a*d + b = t */
  anchorD: Float32Array;
  anchorT: Float32Array;
  pairs: { i: number; dj: Float32Array; di: Float32Array; g: Float32Array }[];
  metric: boolean;
}

function decimate(raw: RawDepth, target = 128): { dw: number; dh: number; dec: Float32Array } {
  const W = raw.width, H = raw.height;
  const f = Math.max(1, Math.ceil(Math.max(W, H) / target));
  const dw = Math.max(1, Math.floor(W / f));
  const dh = Math.max(1, Math.floor(H / f));
  const dec = new Float32Array(dw * dh);
  const metric = raw.kind === 'metric';
  const ox = (W - dw * f) >> 1, oy = (H - dh * f) >> 1;
  for (let y = 0; y < dh; y++)
    for (let x = 0; x < dw; x++) {
      let s = 0, c = 0;
      for (let yy = 0; yy < f; yy++) {
        const row = (oy + y * f + yy) * W + ox + x * f;
        for (let xx = 0; xx < f; xx++) {
          const v = raw.data[row + xx];
          if (v === v && v !== Infinity && v !== -Infinity && (!metric || v > 0)) {
            s += v;
            c++;
          }
        }
      }
      dec[y * dw + x] = c * 2 >= f * f ? (metric ? c / s : s / c) : NaN;
    }
  return { dw, dh, dec };
}

function bilinearNaN(img: Float32Array, w: number, h: number, x: number, y: number): number {
  // x,y in pixel-centre coordinates (pixel i covers [i, i+1))
  const fx0 = x - 0.5, fy0 = y - 0.5;
  if (fx0 < 0 || fy0 < 0 || fx0 > w - 1 || fy0 > h - 1) return NaN;
  const x0 = Math.min(w - 2, Math.floor(fx0)), y0 = Math.min(h - 2, Math.floor(fy0));
  if (x0 < 0 || y0 < 0) return NaN;
  const fx = fx0 - x0, fy = fy0 - y0;
  const i = y0 * w + x0;
  return (img[i] * (1 - fx) + img[i + 1] * fx) * (1 - fy) + (img[i + w] * (1 - fx) + img[i + w + 1] * fx) * fy;
}

interface LineSolve { a: number; b: number; n: number; rms: number }

/** Robust weighted LS of a*d + b = t minimising relative error (a d + b - t)/t. */
function solveLine(d: Float32Array, t: Float32Array, w0: Float32Array, n: number, fixB0: boolean, init: { a: number; b: number } | null, dLo: number): LineSolve | null {
  if (n < 30) return null;
  let a = init ? init.a : 0;
  let b = init ? init.b : 0;
  let have = !!init;
  let scale = 0.05;
  const res = new Float32Array(n);
  let rms = 0;
  for (let it = 0; it < 6; it++) {
    if (have) {
      for (let k = 0; k < n; k++) res[k] = Math.abs((a * d[k] + b - t[k]) / t[k]);
      const srt = res.slice().sort();
      scale = Math.max(0.01, 1.4826 * srt[n >> 1]);
    }
    const c = 3 * scale;
    let Sw = 0, Sd = 0, St = 0, Sdd = 0, Sdt = 0, se = 0, sn = 0;
    for (let k = 0; k < n; k++) {
      let w = w0[k] / (t[k] * t[k]);
      if (have) {
        const e = res[k];
        if (e >= c) continue;
        const u = e / c;
        w *= (1 - u * u) * (1 - u * u);
        se += e * e;
        sn++;
      }
      const dk = d[k], tk = t[k];
      Sw += w; Sd += w * dk; St += w * tk; Sdd += w * dk * dk; Sdt += w * dk * tk;
    }
    if (have && sn) rms = Math.sqrt(se / sn);
    if (!(Sw > 0)) return null;
    let na: number, nb: number;
    if (fixB0) {
      na = Sdt / Sdd;
      nb = 0;
    } else {
      // tiny ridge on b keeps frames with nearly constant disparity well-posed
      const ridge = 1e-4 * Sw;
      const det = (Sw + ridge) * Sdd - Sd * Sd;
      if (!(Math.abs(det) > 1e-14 * Sw * Sdd)) return null;
      na = ((Sw + ridge) * Sdt - Sd * St) / det;
      nb = (Sdd * St - Sd * Sdt) / det;
    }
    if (!(na > 0) || !isFinite(nb)) {
      if (!have) return null;
      break;
    }
    a = na;
    b = nb;
    have = true;
  }
  if (!have) return null;
  // positive depth over the frame's raw range
  if (!fixB0 && !(a * dLo + b > 1 / 60)) b = 1 / 40 - a * dLo;
  return { a, b, n, rms };
}

/* ------------------------------------------------------------------ */
/* Voxel grid (open addressing hash)                                   */
/* ------------------------------------------------------------------ */

class VoxelGrid {
  cap = 1 << 16;
  mask = this.cap - 1;
  keys = new Float64Array(this.cap).fill(-1);
  slot = new Int32Array(this.cap);
  count = 0;
  sx = new Float32Array(1 << 15);
  sy = new Float32Array(1 << 15);
  sz = new Float32Array(1 << 15);
  sr = new Float32Array(1 << 15);
  sg = new Float32Array(1 << 15);
  sb = new Float32Array(1 << 15);
  sn = new Float32Array(1 << 15);
  constructor(public voxel: number) {}

  private growPoints() {
    const g = (a: Float32Array) => {
      const n = new Float32Array(a.length * 2);
      n.set(a);
      return n;
    };
    this.sx = g(this.sx); this.sy = g(this.sy); this.sz = g(this.sz);
    this.sr = g(this.sr); this.sg = g(this.sg); this.sb = g(this.sb); this.sn = g(this.sn);
  }
  private rehash() {
    const oldK = this.keys, oldS = this.slot;
    this.cap *= 2;
    this.mask = this.cap - 1;
    this.keys = new Float64Array(this.cap).fill(-1);
    this.slot = new Int32Array(this.cap);
    for (let i = 0; i < oldK.length; i++) {
      const key = oldK[i];
      if (key < 0) continue;
      let hsh = this.hash(key);
      while (this.keys[hsh] >= 0) hsh = (hsh + 1) & this.mask;
      this.keys[hsh] = key;
      this.slot[hsh] = oldS[i];
    }
  }
  private hash(key: number): number {
    const lo = key % 4294967296;
    const hi = (key - lo) / 4294967296;
    let x = (lo ^ Math.imul(hi | 0, 0x9e3779b1)) | 0;
    x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
    return (x ^ (x >>> 16)) & this.mask;
  }
  add(x: number, y: number, z: number, r: number, g: number, b: number, w = 1) {
    const inv = 1 / this.voxel;
    const ix = Math.floor(x * inv) + 4096;
    const iy = Math.floor(y * inv) + 4096;
    const iz = Math.floor(z * inv) + 4096;
    if (ix < 0 || iy < 0 || iz < 0 || ix > 8191 || iy > 8191 || iz > 8191) return;
    const key = (ix * 8192 + iy) * 8192 + iz;
    let hsh = this.hash(key);
    for (;;) {
      const kk = this.keys[hsh];
      if (kk === key) break;
      if (kk < 0) {
        if (this.count * 2 >= this.cap) {
          this.rehash();
          hsh = this.hash(key);
          while (this.keys[hsh] >= 0) hsh = (hsh + 1) & this.mask;
        }
        if (this.count >= this.sx.length) this.growPoints();
        this.keys[hsh] = key;
        this.slot[hsh] = this.count++;
        break;
      }
      hsh = (hsh + 1) & this.mask;
    }
    const s = this.slot[hsh];
    this.sx[s] += x * w; this.sy[s] += y * w; this.sz[s] += z * w;
    this.sr[s] += r * w; this.sg[s] += g * w; this.sb[s] += b * w; this.sn[s] += w;
  }
}

/* ------------------------------------------------------------------ */
/* Structure extraction                                                */
/* ------------------------------------------------------------------ */

function findCeiling(py: Float32Array, n: number, camH: number): { height: number; detected: boolean } {
  const lo = camH + 0.2;
  const BIN = 0.025;
  const NB = Math.ceil((8 - lo) / BIN);
  if (NB < 3) return { height: camH + 1, detected: false };
  const hist = new Float32Array(NB);
  let total = 0;
  let top = -Infinity;
  for (let i = 0; i < n; i++) {
    const y = py[i];
    if (y > top) top = y;
    if (y < lo) continue;
    const bi = Math.floor((y - lo) / BIN);
    if (bi < NB) {
      hist[bi]++;
      total++;
    }
  }
  if (total < 60) return { height: isFinite(top) ? Math.max(top, camH + 0.3) : camH + 1, detected: false };
  // smooth (5 bins) and take the strongest peak
  let best = -1, bestV = 0;
  const sm = new Float32Array(NB);
  for (let i = 0; i < NB; i++) {
    let s = 0;
    for (let o = -2; o <= 2; o++) if (i + o >= 0 && i + o < NB) s += hist[i + o];
    sm[i] = s;
    if (s > bestV) {
      bestV = s;
      best = i;
    }
  }
  // a plane concentrates far more points in one bin than walls do: compare to the median occupied bin
  const occ = Array.from(sm).filter((v) => v > 0).sort((a, b) => a - b);
  const med = occ.length ? occ[occ.length >> 1] : 0;
  const detected = bestV >= 60 && bestV >= 2.5 * med;
  if (!detected) {
    // highest well-populated level
    const srt = Float32Array.from(py.subarray(0, n)).sort();
    return { height: Math.max(srt[Math.floor(0.995 * (n - 1))], camH + 0.3), detected: false };
  }
  const c = lo + (best + 0.5) * BIN;
  let s = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    const y = py[i];
    if (Math.abs(y - c) < 0.08) {
      s += y;
      cnt++;
    }
  }
  return { height: cnt ? s / cnt : c, detected: true };
}

/** Angle (rad, in (-45°,45°]) of rotation about Y that makes the walls axis aligned. */
function findWallAngle(xs: Float32Array, zs: Float32Array, n: number): number {
  if (n < 50) return 0;
  let maxR = 0;
  for (let i = 0; i < n; i++) {
    const r = Math.abs(xs[i]) + Math.abs(zs[i]);
    if (r > maxR) maxR = r;
  }
  maxR = Math.min(maxR, 40);
  const BIN = 0.04;
  const NB = Math.ceil((2 * maxR) / BIN) + 2;
  const hu = new Float32Array(NB);
  const hv = new Float32Array(NB);
  const stride = Math.max(1, Math.floor(n / 30000));
  const score = (th: number): number => {
    hu.fill(0);
    hv.fill(0);
    const c = Math.cos(th), s = Math.sin(th);
    for (let i = 0; i < n; i += stride) {
      const u = c * xs[i] + s * zs[i];
      const v = -s * xs[i] + c * zs[i];
      const bu = ((u + maxR) / BIN) | 0;
      const bv = ((v + maxR) / BIN) | 0;
      if (bu >= 0 && bu < NB) hu[bu]++;
      if (bv >= 0 && bv < NB) hv[bv]++;
    }
    let sc = 0;
    for (let i = 0; i < NB; i++) sc += hu[i] * hu[i] + hv[i] * hv[i];
    return sc;
  };
  const D = Math.PI / 180;
  let best = 0, bestS = -1;
  for (let deg = 0; deg < 90; deg += 1) {
    const s = score(deg * D);
    if (s > bestS) {
      bestS = s;
      best = deg * D;
    }
  }
  const c0 = best;
  for (let dd = -1; dd <= 1.0001; dd += 0.1) {
    const s = score(c0 + dd * D);
    if (s > bestS) {
      bestS = s;
      best = c0 + dd * D;
    }
  }
  // normalise to (-45°, 45°]
  while (best > Math.PI / 4) best -= Math.PI / 2;
  while (best <= -Math.PI / 4) best += Math.PI / 2;
  return best;
}

interface Run { type: 0 | 1 | 2; c: number; k0: number; k1: number } // 0: x' = c, 1: z' = c, 2: free point

function outlineTol(r: number): number {
  return Math.max(0.06, 0.03 * r);
}

/**
 * Floor outline in the wall-aligned frame from per-azimuth robust ranges, regularised to
 * axis-aligned segments where the data supports it. Returns CCW polygon (x', z').
 */
function buildOutline(ax: Float32Array, az: Float32Array, ay: Float32Array, n: number, ceil: number): [number, number][] {
  const NA = 180;
  const lists: number[][] = [];
  const listsAll: number[][] = [];
  for (let i = 0; i < NA; i++) {
    lists.push([]);
    listsAll.push([]);
  }
  const yLo = 0.3, yHi = Math.max(0.8, ceil - 0.15);
  for (let i = 0; i < n; i++) {
    const r = Math.hypot(ax[i], az[i]);
    if (r < 0.2) continue;
    let bin = Math.floor(((Math.atan2(az[i], ax[i]) + Math.PI) / (2 * Math.PI)) * NA);
    if (bin >= NA) bin = NA - 1;
    if (ay[i] > yLo && ay[i] < yHi) lists[bin].push(r);
    listsAll[bin].push(r);
  }
  const range = new Float32Array(NA).fill(NaN);
  for (let b = 0; b < NA; b++) {
    const l = lists[b].length >= 8 ? lists[b] : listsAll[b];
    if (l.length < 5) continue;
    l.sort((p, q) => p - q);
    range[b] = l[Math.min(l.length - 1, Math.floor(0.85 * l.length))];
  }
  // 3-tap circular median to remove spikes
  const rf = new Float32Array(NA);
  for (let b = 0; b < NA; b++) {
    const v = [range[(b + NA - 1) % NA], range[b], range[(b + 1) % NA]].filter((q) => q === q).sort((p, q) => p - q);
    rf[b] = range[b] === range[b] && v.length ? v[v.length >> 1] : NaN;
  }
  // boundary points in azimuth order
  const bx: number[] = [], bz: number[] = [], br: number[] = [];
  for (let b = 0; b < NA; b++) {
    if (!(rf[b] === rf[b])) continue;
    const a = ((b + 0.5) / NA) * 2 * Math.PI - Math.PI;
    bx.push(rf[b] * Math.cos(a));
    bz.push(rf[b] * Math.sin(a));
    br.push(rf[b]);
  }
  const m = bx.length;
  if (m < 8) return [];

  // greedy longest-run segmentation into x'=const / z'=const runs
  const MINRUN = 4;
  const segment = (start: number): Run[] => {
    const runs: Run[] = [];
    let k = 0;
    while (k < m) {
      let bestLen = 0, bestType: 0 | 1 = 0, bestC = 0;
      for (const type of [0, 1] as const) {
        const coord = type === 0 ? bx : bz;
        let sum = 0, len = 0;
        const vals: number[] = [];
        for (let j = k; j < m; j++) {
          const idx = (start + j) % m;
          const v = coord[idx];
          if (len > 0 && Math.abs(v - sum / len) > outlineTol(br[idx])) break;
          sum += v;
          len++;
          vals.push(v);
        }
        if (len > bestLen) {
          bestLen = len;
          bestType = type;
          vals.sort((p, q) => p - q);
          bestC = vals[vals.length >> 1];
        }
      }
      if (bestLen >= MINRUN) {
        runs.push({ type: bestType, c: bestC, k0: (start + k) % m, k1: (start + k + bestLen - 1) % m });
        k += bestLen;
      } else {
        const idx = (start + k) % m;
        runs.push({ type: 2, c: 0, k0: idx, k1: idx });
        k++;
      }
    }
    return runs;
  };
  let runs = segment(0);
  // restart at a run boundary so no wall is split by the arbitrary azimuth origin
  const firstBreak = runs.findIndex((r, i) => i > 0 && r.type !== 2 && (runs[i - 1].type !== r.type || Math.abs(runs[i - 1].c - r.c) > 0.05));
  if (firstBreak > 0) runs = segment(runs[firstBreak].k0);

  const startPt = (r: Run): [number, number] => (r.type === 0 ? [r.c, bz[r.k0]] : r.type === 1 ? [bx[r.k0], r.c] : [bx[r.k0], bz[r.k0]]);
  const endPt = (r: Run): [number, number] => (r.type === 0 ? [r.c, bz[r.k1]] : r.type === 1 ? [bx[r.k1], r.c] : [bx[r.k1], bz[r.k1]]);
  const poly: [number, number][] = [];
  const R = runs.length;
  for (let i = 0; i < R; i++) {
    const cur = runs[i];
    const nxt = runs[(i + 1) % R];
    if (cur.type === 2) {
      poly.push([bx[cur.k0], bz[cur.k0]]);
      if (nxt.type !== 2 && R > 1) poly.push(startPt(nxt));
      continue;
    }
    if (R === 1) {
      poly.push(startPt(cur), endPt(cur));
      break;
    }
    if (nxt.type === 2) {
      poly.push(endPt(cur));
    } else if (nxt.type !== cur.type) {
      poly.push(cur.type === 0 ? [cur.c, nxt.c] : [nxt.c, cur.c]);
    } else {
      // jog between two parallel walls
      const e = endPt(cur), s = startPt(nxt);
      if (cur.type === 0) {
        const zj = (e[1] + s[1]) / 2;
        poly.push([cur.c, zj], [nxt.c, zj]);
      } else {
        const xj = (e[0] + s[0]) / 2;
        poly.push([xj, cur.c], [xj, nxt.c]);
      }
    }
  }
  return simplifyPolygon(poly, 0.03);
}

/** Remove duplicate / collinear vertices (closed polygon). */
function simplifyPolygon(p: [number, number][], eps: number): [number, number][] {
  let pts = p.filter((q, i) => {
    const o = p[(i + p.length - 1) % p.length];
    return Math.hypot(q[0] - o[0], q[1] - o[1]) > 1e-4;
  });
  let changed = true;
  while (changed && pts.length > 3) {
    changed = false;
    for (let i = 0; i < pts.length && pts.length > 3; i++) {
      const a = pts[(i + pts.length - 1) % pts.length];
      const b = pts[i];
      const c = pts[(i + 1) % pts.length];
      const dx = c[0] - a[0], dz = c[1] - a[1];
      const len = Math.hypot(dx, dz);
      const dist = len < 1e-6 ? Math.hypot(b[0] - a[0], b[1] - a[1]) : Math.abs((b[0] - a[0]) * dz - (b[1] - a[1]) * dx) / len;
      if (dist < eps) {
        pts.splice(i, 1);
        changed = true;
        i--;
      }
    }
  }
  return pts;
}

function polygonArea(p: [number, number][]): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const a = p[i], b = p[(i + 1) % p.length];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return s / 2;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

/**
 * Fuse a rotational scan into a room model. See the file header.
 *
 * Output conventions:
 *  - points: world frame of the frame rotations (floor y = 0, scanner at x = z = 0, camera at y = cameraHeight).
 *  - wallAngle w: rotating by w about +Y (x' = cos w * x + sin w * z, z' = -sin w * x + cos w * z; same as
 *    THREE's rotateY(w)) makes the walls axis aligned. Range (-45°, 45°].
 *  - dimensions.width / length: extents of the floor outline along x' / z'.
 *  - floorPolygon: world XZ, counter-clockwise in the (x, z) plane (Σ x_i z_{i+1} - x_{i+1} z_i > 0).
 *  - calibrations[id].upCam is R^T (0,1,0); to place scan-frame pixels in the scan world use the frame's
 *    rotation (camToWorld() only knows gravity, its yaw is per-frame).
 */
export function fuseRoomScan(frames: ScanFrame[], opts: FuseOptions = {}): RoomScanResult {
  const n = frames.length;
  const voxel0 = opts.voxel && opts.voxel > 0 ? opts.voxel : 0.035;
  const maxPoints = opts.maxPoints && opts.maxPoints > 0 ? opts.maxPoints : 400000;
  const maxRange = opts.maxRange && opts.maxRange > 0 ? opts.maxRange : 15;
  const userH = opts.cameraHeight && opts.cameraHeight > 0 ? opts.cameraHeight : undefined;

  // ---- 1. per-frame preparation + floor calibration ------------------------------------------
  const preps: Prep[] = [];
  for (const frame of frames) {
    const R = frame.rotation;
    const up: Vec3 = [R[3], R[4], R[5]];
    const { dw, dh, dec } = decimate(frame.raw);
    const k = scaleIntrinsics(frame.intrinsics, dw, dh);
    // the decimation crops a few px: correct the principal point (negligible but free)
    const vals = Float32Array.from(dec).filter((v) => v === v).sort();
    const dLo = vals.length ? vals[Math.floor(0.005 * (vals.length - 1))] : 0;
    const step = Math.max(1, Math.round(Math.max(dw, dh) / 34));
    const sIdx: number[] = [], sx: number[] = [], sy: number[] = [], sd: number[] = [];
    for (let y = step >> 1; y < dh; y += step)
      for (let x = step >> 1; x < dw; x += step) {
        const v = dec[y * dw + x];
        if (!(v === v)) continue;
        sIdx.push(y * dw + x);
        sx.push((x + 0.5 - k.cx) / k.fx);
        sy.push((y + 0.5 - k.cy) / k.fy);
        sd.push(v);
      }
    preps.push({
      frame, R, up, dw, dh, dec, k, dLo,
      sIdx: Int32Array.from(sIdx), sx: Float32Array.from(sx), sy: Float32Array.from(sy), sd: Float32Array.from(sd),
      a: 0, b: 0, calibrated: false, floorCal: null,
      anchorD: new Float32Array(0), anchorT: new Float32Array(0), pairs: [],
      metric: frame.raw.kind === 'metric',
    });
  }

  const floorCals: (CalibrationResult | null)[] = preps.map((p) => {
    if (p.up[2] > Math.sin((35 * Math.PI) / 180)) return null; // looking up > 35°: no floor in view
    const c = solveCalibration(p.frame.raw, p.frame.intrinsics, { upCam: p.up, refineUp: false });
    return c.fallback ? null : c;
  });
  // shared camera height
  let h = userH ?? ASSUMED_CAMERA_HEIGHT;
  let scaleSource: DepthCalibration['scaleSource'] = userH !== undefined ? 'user-height' : 'assumed-height';
  if (userH === undefined) {
    const hs: number[] = [];
    floorCals.forEach((c, i) => {
      if (c && preps[i].metric && c.floorFraction >= 0.05) hs.push(c.unitA);
    });
    if (hs.length) {
      hs.sort((p, q) => p - q);
      h = hs[hs.length >> 1];
      scaleSource = 'metric-model';
    }
  }
  // Accept floor fits best-first; a fit that contradicts already accepted overlapping frames (a
  // false floor: a bed, a rug edge, a table top filling the view) is demoted and gets its
  // calibration from its neighbours instead.
  const order = preps.map((_, i) => i).filter((i) => floorCals[i]).sort((p, q) => (floorCals[q] as CalibrationResult).floorFraction - (floorCals[p] as CalibrationResult).floorFraction);
  let anyFloor = false;
  const bestWeak = order.length ? order[0] : -1;
  for (const j of order) {
    const c = floorCals[j] as CalibrationResult;
    if (c.floorFraction < 0.05) continue;
    const pj = preps[j];
    const a = c.unitA / h, b = c.unitB / h;
    // median relative disagreement with accepted frames on the overlap
    const diffs: number[] = [];
    for (let i = 0; i < n; i++) {
      const pi = preps[i];
      if (i === j || !pi.calibrated) continue;
      const M = mulMat3(transposeMat3(pi.R), pj.R);
      if (M[8] < 0.3) continue;
      for (let s = 0; s < pj.sd.length; s++) {
        const x = pj.sx[s], y = pj.sy[s];
        const rz = M[6] * x + M[7] * y + M[8];
        if (rz < 0.15) continue;
        const u = (pi.k.fx * (M[0] * x + M[1] * y + M[2])) / rz + pi.k.cx;
        const v = (pi.k.fy * (M[3] * x + M[4] * y + M[5])) / rz + pi.k.cy;
        if (u < 1 || v < 1 || u > pi.dw - 1 || v > pi.dh - 1) continue;
        const dv = bilinearNaN(pi.dec, pi.dw, pi.dh, u, v);
        if (!(dv === dv)) continue;
        const t = rz * (pi.a * dv + pi.b);
        const mine = a * pj.sd[s] + b;
        if (t > 1 / 40 && mine > 0) diffs.push(Math.abs(mine - t) / t);
      }
    }
    if (diffs.length >= 60) {
      diffs.sort((p, q) => p - q);
      if (diffs[diffs.length >> 1] > 0.12) continue; // contradicts better-supported frames
    }
    pj.floorCal = c;
    pj.a = a;
    pj.b = b;
    pj.calibrated = true;
    anyFloor = true;
  }
  // floor anchors
  for (const p of preps) {
    if (!p.floorCal) continue;
    const ad: number[] = [], at: number[] = [];
    for (let s = 0; s < p.sd.length; s++) {
      const q = -(p.up[0] * p.sx[s] + p.up[1] * p.sy[s] + p.up[2]);
      if (q <= MIN_Q) continue;
      const pred = (p.a * p.sd[s] + p.b) * h;
      const thr = 0.04 * Math.max(pred, 0.5);
      if (Math.abs(pred - q) < thr) {
        ad.push(p.sd[s]);
        at.push(q / h);
      }
    }
    p.anchorD = Float32Array.from(ad);
    p.anchorT = Float32Array.from(at);
  }

  // ---- 2. overlaps --------------------------------------------------------------------------
  for (let j = 0; j < n; j++) {
    const pj = preps[j];
    const ns = pj.sd.length;
    for (let i = 0; i < n; i++) {
      if (i === j) continue;
      const pi = preps[i];
      const M = mulMat3(transposeMat3(pi.R), pj.R);
      if (M[8] < -0.2) continue; // looking in opposite directions
      const dj: number[] = [], di: number[] = [], gg: number[] = [];
      for (let s = 0; s < ns; s++) {
        const x = pj.sx[s], y = pj.sy[s];
        const rz = M[6] * x + M[7] * y + M[8];
        if (rz < 0.15) continue;
        const rx = M[0] * x + M[1] * y + M[2];
        const ry = M[3] * x + M[4] * y + M[5];
        const u = (pi.k.fx * rx) / rz + pi.k.cx;
        const v = (pi.k.fy * ry) / rz + pi.k.cy;
        if (u < 1 || v < 1 || u > pi.dw - 1 || v > pi.dh - 1) continue;
        const dv = bilinearNaN(pi.dec, pi.dw, pi.dh, u, v);
        if (!(dv === dv)) continue;
        dj.push(pj.sd[s]);
        di.push(dv);
        gg.push(rz);
      }
      if (dj.length >= 12) pj.pairs.push({ i, dj: Float32Array.from(dj), di: Float32Array.from(di), g: Float32Array.from(gg) });
    }
  }

  const ANCHOR_W = 4;
  const maxEq = preps.reduce((m, p) => Math.max(m, p.anchorD.length + p.pairs.reduce((s, q) => s + q.dj.length, 0)), 0);
  const eqD = new Float32Array(maxEq);
  const eqT = new Float32Array(maxEq);
  const eqW = new Float32Array(maxEq);
  const solveFrame = (j: number): LineSolve | null => {
    const p = preps[j];
    let m = 0;
    for (let s = 0; s < p.anchorD.length; s++) {
      eqD[m] = p.anchorD[s];
      eqT[m] = p.anchorT[s];
      eqW[m++] = ANCHOR_W;
    }
    for (const pr of p.pairs) {
      const o = preps[pr.i];
      if (!o.calibrated) continue;
      for (let s = 0; s < pr.dj.length; s++) {
        const t = pr.g[s] * (o.a * pr.di[s] + o.b);
        if (!(t > 1 / 40)) continue;
        eqD[m] = pr.dj[s];
        eqT[m] = t;
        eqW[m++] = 1;
      }
    }
    return solveLine(eqD, eqT, eqW, m, p.metric, p.calibrated ? { a: p.a, b: p.b } : null, p.dLo);
  };

  // propagate to frames without floor, most-overlapped first
  for (;;) {
    let bestJ = -1, bestC = 0;
    for (let j = 0; j < n; j++) {
      if (preps[j].calibrated) continue;
      let c = 0;
      for (const pr of preps[j].pairs) if (preps[pr.i].calibrated) c += pr.dj.length;
      if (c > bestC) {
        bestC = c;
        bestJ = j;
      }
    }
    if (bestJ < 0 || bestC < 40) break;
    const r = solveFrame(bestJ);
    if (r) {
      preps[bestJ].a = r.a;
      preps[bestJ].b = r.b;
      preps[bestJ].calibrated = true;
    } else {
      // cannot be solved now: forget its overlaps so the loop terminates
      preps[bestJ].pairs = [];
    }
  }
  // global refinement
  let overlapRms = 0;
  for (let sweep = 0; sweep < 4; sweep++) {
    let se = 0, sn = 0;
    for (let j = 0; j < n; j++) {
      if (!preps[j].calibrated) continue;
      const r = solveFrame(j);
      if (!r) continue;
      preps[j].a = r.a;
      preps[j].b = r.b;
      se += r.rms * r.rms;
      sn++;
    }
    overlapRms = sn ? Math.sqrt(se / sn) : 0;
  }

  // ---- 3. fusion ----------------------------------------------------------------------------
  const fuse = (voxel: number): VoxelGrid => {
    const grid = new VoxelGrid(voxel);
    for (const p of preps) {
      if (!p.calibrated) continue;
      const raw = p.frame.raw;
      const W = raw.width, H = raw.height;
      const k = scaleIntrinsics(p.frame.intrinsics, W, H);
      const st = Math.max(1, Math.round(Math.max(W, H) / 260));
      const thr = 0.02 + 0.03 * st;
      const col = p.frame.color;
      const R = p.R;
      const a = p.a, b = p.b;
      const data = raw.data;
      const metric = p.metric;
      const invAt = (i: number): number => {
        const v = data[i];
        return metric ? a / v : a * v + b;
      };
      const minInv = 1 / maxRange;
      for (let v = st; v < H - st; v += st) {
        const ry = (v + 0.5 - k.cy) / k.fy;
        const cy = Math.min(col.height - 1, Math.floor(((v + 0.5) * col.height) / H));
        for (let u = st; u < W - st; u += st) {
          const i = v * W + u;
          const inv = invAt(i);
          if (!(inv > minInv)) continue;
          // flying pixels: relative inverse-depth jump to any 4-neighbour
          const t = thr * inv;
          if (Math.abs(invAt(i - st) - inv) > t || Math.abs(invAt(i + st) - inv) > t || Math.abs(invAt(i - st * W) - inv) > t || Math.abs(invAt(i + st * W) - inv) > t) continue;
          const z = 1 / inv;
          const rx = (u + 0.5 - k.cx) / k.fx;
          const X = rx * z, Y = ry * z;
          if (X * X + Y * Y + z * z > maxRange * maxRange) continue;
          const wx = R[0] * X + R[1] * Y + R[2] * z;
          const wy = R[3] * X + R[4] * Y + R[5] * z + h;
          const wz = R[6] * X + R[7] * Y + R[8] * z;
          const ci = (cy * col.width + Math.min(col.width - 1, Math.floor(((u + 0.5) * col.width) / W))) * 4;
          grid.add(wx, wy, wz, col.data[ci], col.data[ci + 1], col.data[ci + 2]);
        }
      }
    }
    return grid;
  };
  let grid = fuse(voxel0);
  // cap: merge into coarser voxels
  for (let guard = 0; guard < 6 && grid.count > maxPoints; guard++) {
    const nv = grid.voxel * Math.sqrt(grid.count / maxPoints) * 1.06;
    const g2 = new VoxelGrid(nv);
    for (let i = 0; i < grid.count; i++) {
      const w = grid.sn[i];
      g2.add(grid.sx[i] / w, grid.sy[i] / w, grid.sz[i] / w, grid.sr[i] / w, grid.sg[i] / w, grid.sb[i] / w, w);
    }
    grid = g2;
  }
  let np = grid.count;
  if (np > maxPoints) np = maxPoints; // (cannot normally happen after the loop above)
  const points = new Float32Array(np * 3);
  const colors = new Uint8Array(np * 3);
  const py = new Float32Array(np);
  for (let i = 0; i < np; i++) {
    const w = grid.sn[i];
    points[i * 3] = grid.sx[i] / w;
    points[i * 3 + 1] = py[i] = grid.sy[i] / w;
    points[i * 3 + 2] = grid.sz[i] / w;
    colors[i * 3] = grid.sr[i] / w;
    colors[i * 3 + 1] = grid.sg[i] / w;
    colors[i * 3 + 2] = grid.sb[i] / w;
  }

  // ---- 4. structure --------------------------------------------------------------------------
  let { height: ceilingHeight, detected: ceilingDetected } = findCeiling(py, np, h);
  if (opts.ceilingHeight && opts.ceilingHeight > 0 && ceilingDetected && ceilingHeight > 0.2) {
    const s = opts.ceilingHeight / ceilingHeight;
    for (let i = 0; i < points.length; i++) points[i] *= s;
    for (let i = 0; i < np; i++) py[i] *= s;
    h *= s;
    for (const p of preps) {
      p.a /= s;
      p.b /= s;
    }
    ceilingHeight = opts.ceilingHeight;
    scaleSource = 'reference-measurement';
  } else if (opts.ceilingHeight && opts.ceilingHeight > 0 && !ceilingDetected) {
    ceilingHeight = opts.ceilingHeight; // not seen in the scan: take the user's word, keep the scale
  }

  // wall band points
  const bandLo = 0.4, bandHi = Math.max(1.0, ceilingHeight - 0.2);
  let nb = 0;
  for (let i = 0; i < np; i++) if (py[i] > bandLo && py[i] < bandHi) nb++;
  const useBand = nb >= 200;
  const wxs = new Float32Array(useBand ? nb : np);
  const wzs = new Float32Array(useBand ? nb : np);
  for (let i = 0, j = 0; i < np; i++) {
    if (useBand && !(py[i] > bandLo && py[i] < bandHi)) continue;
    wxs[j] = points[i * 3];
    wzs[j++] = points[i * 3 + 2];
  }
  const wallAngle = findWallAngle(wxs, wzs, wxs.length);
  const ca = Math.cos(wallAngle), sa = Math.sin(wallAngle);
  const ax = new Float32Array(np);
  const az = new Float32Array(np);
  for (let i = 0; i < np; i++) {
    const x = points[i * 3], z = points[i * 3 + 2];
    ax[i] = ca * x + sa * z;
    az[i] = -sa * x + ca * z;
  }
  let outline = buildOutline(ax, az, py, np, ceilingHeight);
  if (outline.length < 3 || !(Math.abs(polygonArea(outline)) > 0.05)) {
    // fallback: robust bounding rectangle
    const sxs = Float32Array.from(ax).sort();
    const szs = Float32Array.from(az).sort();
    const q = (a: Float32Array, f: number) => (a.length ? a[Math.floor(f * (a.length - 1))] : 0);
    const x0 = q(sxs, 0.02), x1 = q(sxs, 0.98), z0 = q(szs, 0.02), z1 = q(szs, 0.98);
    outline = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
  }
  if (polygonArea(outline) < 0) outline.reverse();
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const [x, z] of outline) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const floorPolygon: [number, number][] = outline.map(([x, z]) => [ca * x - sa * z, sa * x + ca * z]);

  const calibrations: Record<string, DepthCalibration> = {};
  const frameIds: string[] = [];
  const droppedFrameIds: string[] = [];
  for (const p of preps) {
    if (!p.calibrated) {
      droppedFrameIds.push(p.frame.id);
      continue;
    }
    frameIds.push(p.frame.id);
    calibrations[p.frame.id] = {
      kind: p.frame.raw.kind,
      a: p.metric ? 1 / p.a : p.a,
      b: p.metric ? 0 : p.b,
      upCam: p.up,
      cameraHeight: h,
      floorConfidence: p.floorCal ? p.floorCal.floorConfidence : 0,
      scaleSource,
    };
  }
  return {
    points,
    colors,
    floorPolygon,
    ceilingHeight,
    dimensions: { width: maxX - minX, length: maxZ - minZ, height: ceilingHeight },
    wallAngle,
    frameIds,
    calibrations,
    cameraHeight: h,
    ceilingDetected,
    droppedFrameIds,
    overlapRms,
  };
}
