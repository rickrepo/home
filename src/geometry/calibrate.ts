/**
 * Raw monocular depth  ->  metric depth, gravity and floor.
 *
 * MATHS (relative-disparity, e.g. Depth Anything V2:  1/z = a*raw + b)
 * A floor pixel with normalised ray r = ((u-cx)/fx, (v-cy)/fy, 1) satisfies up·(z r) = -h, so
 *        1/z = q/h        with  q = -(up·r)  (> 0 below the horizon)
 *   =>   A*raw + B = q    with  A = a*h, B = b*h          ("unit-height" calibration)
 * i.e. the floor is a PLANE in (x, y, raw) space:  raw = p·r,  and  up = -A (p + beta*ez),
 * beta = B/A.  Consequences that shape the solver:
 *  - Metric scale (h) is never observable from the image: it comes from the user.
 *  - The floor alone fixes roll but NOT pitch: for every beta there is an `up` on a 1-D family
 *    that explains the floor perfectly (the unknown disparity shift b is exactly a pitch
 *    ambiguity). Pitch is resolved by (1) the device-sensor prior, (2) the rest of the scene:
 *    with the right beta walls are vertical (normal ⟂ up), with a wrong one they lean,
 *    (3) user reference measurements at different depths, (4) a weak pitch prior.
 *
 * PIPELINE
 *  0. Box-decimate raw to ~5-6k cells; fit a local disparity-space plane per cell (5x5).
 *  1. RANSAC a floor plane in (x, y, raw) space; hypotheses must be compatible with the allowed
 *     pitch/roll range; score = soft inliers - 2 * (cells BELOW the plane), which rejects table
 *     tops / beds (the floor is the lowest surface).
 *  2. Search `up` (coarse-to-fine over pitch/roll). For each candidate, (A,B) follows in closed
 *     form from sufficient statistics of the floor inliers; the score is floor fit + wall
 *     verticality + reference consistency + priors.
 *  3. Final IRLS for (A,B) over all below-horizon cells, positivity guard, scale.
 * 'metric' raw (z = a*raw) runs the same machinery on 1/raw with beta fixed to 0.
 */
import type { DepthCalibration, FloatImage, GrayImage, Intrinsics, RawDepth, ReferenceMeasurement, Vec3 } from '../core/types';
import { normalize, pitchFromUp, rollFromUp, scaleIntrinsics, upFromPitchRoll } from './camera';
import { makeRng, sampleBilinear } from './sampling';

const DEG = Math.PI / 180;
/** Default assumed camera height (standing adult holding a phone at chest/eye level), metres. */
export const ASSUMED_CAMERA_HEIGHT = 1.45;
/** Relative height tolerance (fraction of camera height) of a floor inlier near the camera. */
const TAU = 0.04;
/** Farthest depth (m) the far 0.5-percentile of raw may map to before the positivity guard kicks in. */
const MAX_FAR_DEPTH = 30;
const MIN_Q = 0.03;

export interface SolveOptions {
  /** World-up in camera frame from device sensors (prior, refined within ±6°). */
  upCam?: Vec3;
  /** Known camera height above the floor, metres. */
  cameraHeight?: number;
  references?: ReferenceMeasurement[];
  /** Set false to keep opts.upCam exactly (room scans: rotations must stay mutually consistent). Default true. */
  refineUp?: boolean;
}

/** DepthCalibration plus diagnostics. */
export interface CalibrationResult extends DepthCalibration {
  /** Fraction of ALL pixels that lie on the fitted floor. */
  floorFraction: number;
  /** Camera pitch (rad, + = looking down) and roll of the solved upCam. */
  pitch: number;
  roll: number;
  /** True when no floor consensus was found and a heuristic calibration is returned. */
  fallback: boolean;
  /** RMS height (metres, at the solved scale) of floor inliers about the plane. */
  floorRms: number;
  /** Fraction of pixels on surfaces that come out vertical (walls) — evidence that fixed the pitch. */
  wallFraction: number;
  /** Unit-height calibration: A = a*cameraHeight, B = b*cameraHeight (relative) / A = cameraHeight/a (metric). */
  unitA: number;
  unitB: number;
}

/* ------------------------------------------------------------------ */
/* Decimated grid                                                      */
/* ------------------------------------------------------------------ */

interface Grid {
  gw: number;
  gh: number;
  n: number;
  /** disparity-like value per cell (raw for relative, 1/raw for metric); NaN if invalid */
  d: Float32Array;
  /** normalised ray coords of the cell centre */
  x: Float32Array;
  y: Float32Array;
  valid: Uint8Array;
  nValid: number;
  /** local disparity-space plane d = px*x + py*y + pz */
  px: Float32Array;
  py: Float32Array;
  pz: Float32Array;
  /** 0..1 planarity weight of the local fit */
  planar: Float32Array;
  dLo: number;
  dHi: number;
  range: number;
}

function buildGrid(raw: RawDepth, k: Intrinsics, targetCells = 5600): Grid {
  const W = raw.width;
  const H = raw.height;
  const metric = raw.kind === 'metric';
  const s = Math.max(1, Math.ceil(Math.sqrt((W * H) / targetCells)));
  const gw = Math.max(1, Math.floor(W / s));
  const gh = Math.max(1, Math.floor(H / s));
  const offX = (W - gw * s) >> 1;
  const offY = (H - gh * s) >> 1;
  const n = gw * gh;
  const d = new Float32Array(n);
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const valid = new Uint8Array(n);
  const data = raw.data;
  let nValid = 0;
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      let sum = 0;
      let cnt = 0;
      const y0 = offY + gy * s;
      const x0 = offX + gx * s;
      for (let yy = 0; yy < s; yy++) {
        const row = (y0 + yy) * W + x0;
        for (let xx = 0; xx < s; xx++) {
          const v = data[row + xx];
          if (v === v && v !== Infinity && v !== -Infinity && (!metric || v > 0)) {
            sum += v;
            cnt++;
          }
        }
      }
      const i = gy * gw + gx;
      x[i] = (x0 + s / 2 - k.cx) / k.fx;
      y[i] = (y0 + s / 2 - k.cy) / k.fy;
      if (cnt * 2 >= s * s) {
        const m = sum / cnt;
        d[i] = metric ? 1 / m : m;
        valid[i] = 1;
        nValid++;
      } else {
        d[i] = NaN;
      }
    }
  }
  // robust range
  const vals = new Float32Array(nValid);
  for (let i = 0, j = 0; i < n; i++) if (valid[i]) vals[j++] = d[i];
  vals.sort();
  const qv = (q: number) => (nValid ? vals[Math.min(nValid - 1, Math.max(0, Math.round(q * (nValid - 1))))] : 0);
  const dLo = qv(0.005);
  const dHi = qv(0.995);
  const range = Math.max(dHi - dLo, 1e-9);

  // local planes (5x5 least squares in cell units, converted to ray units)
  const px = new Float32Array(n);
  const py = new Float32Array(n);
  const pz = new Float32Array(n);
  const planar = new Float32Array(n);
  const dxRay = s / k.fx;
  const dyRay = s / k.fy;
  const R = 2;
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const i = gy * gw + gx;
      if (!valid[i]) continue;
      let S1 = 0, Sx = 0, Sy = 0, Sxx = 0, Sxy = 0, Syy = 0, Sd = 0, Sxd = 0, Syd = 0, Sdd = 0;
      const d0 = d[i];
      for (let oy = -R; oy <= R; oy++) {
        const yy = gy + oy;
        if (yy < 0 || yy >= gh) continue;
        for (let ox = -R; ox <= R; ox++) {
          const xx = gx + ox;
          if (xx < 0 || xx >= gw) continue;
          const j = yy * gw + xx;
          if (!valid[j]) continue;
          const dv = d[j] - d0;
          S1++; Sx += ox; Sy += oy; Sxx += ox * ox; Sxy += ox * oy; Syy += oy * oy;
          Sd += dv; Sxd += ox * dv; Syd += oy * dv; Sdd += dv * dv;
        }
      }
      if (S1 < 9) continue;
      // solve [S1 Sx Sy; Sx Sxx Sxy; Sy Sxy Syy] [c g h]' = [Sd Sxd Syd]'
      const det = S1 * (Sxx * Syy - Sxy * Sxy) - Sx * (Sx * Syy - Sxy * Sy) + Sy * (Sx * Sxy - Sxx * Sy);
      if (Math.abs(det) < 1e-9) continue;
      const c = (Sd * (Sxx * Syy - Sxy * Sxy) - Sx * (Sxd * Syy - Sxy * Syd) + Sy * (Sxd * Sxy - Sxx * Syd)) / det;
      const g = (S1 * (Sxd * Syy - Sxy * Syd) - Sd * (Sx * Syy - Sxy * Sy) + Sy * (Sx * Syd - Sxd * Sy)) / det;
      const hh = (S1 * (Sxx * Syd - Sxd * Sxy) - Sx * (Sx * Syd - Sxd * Sy) + Sd * (Sx * Sxy - Sxx * Sy)) / det;
      const ss = Math.max(0, Sdd - (c * Sd + g * Sxd + hh * Syd));
      const rms = Math.sqrt(ss / S1);
      const gxr = g / dxRay;
      const gyr = hh / dyRay;
      px[i] = gxr;
      py[i] = gyr;
      pz[i] = d0 + c - gxr * x[i] - gyr * y[i];
      const scale = 0.012 * Math.max(d0 - dLo, 0.3 * range);
      planar[i] = 1 / (1 + (rms / scale) * (rms / scale));
    }
  }
  return { gw, gh, n, d, x, y, valid, nValid, px, py, pz, planar, dLo, dHi, range };
}

/* ------------------------------------------------------------------ */
/* Step 1: floor plane in disparity space                              */
/* ------------------------------------------------------------------ */

interface UpRange {
  pitchMin: number;
  pitchMax: number;
  rollCenter: number;
  rollTol: number;
  /** metric depth: disparity shift fixed to zero */
  fixBeta0: boolean;
}

function feasible(px: number, py: number, pz: number, g: Grid, r: UpRange): boolean {
  if (!(py > 0)) return false;
  const hyp = Math.hypot(px, py);
  const roll = Math.atan2(-px, py);
  let dr = roll - r.rollCenter;
  if (dr > Math.PI) dr -= 2 * Math.PI;
  else if (dr < -Math.PI) dr += 2 * Math.PI;
  if (Math.abs(dr) > r.rollTol) return false;
  let bLo = hyp * Math.tan(r.pitchMin) - pz;
  const bHi = hyp * Math.tan(r.pitchMax) - pz;
  if (r.fixBeta0) return bLo <= 0 && bHi >= 0;
  // positive depth for (nearly) every pixel: dLo + beta > 0
  bLo = Math.max(bLo, -g.dLo + 0.005 * g.range);
  return bHi > bLo;
}

function scorePlane(px: number, py: number, pz: number, g: Grid, idx: Int32Array, count: number): number {
  const { d, x, y, dLo } = g;
  const minT = 0.5 * g.range;
  let s = 0;
  for (let k = 0; k < count; k++) {
    const i = idx[k];
    const pred = px * x[i] + py * y[i] + pz;
    const e = d[i] - pred;
    const t0 = pred - dLo;
    const thr = TAU * (t0 > minT ? t0 : minT);
    if (e < thr && e > -thr) {
      const u = e / thr;
      s += 1 - u * u;
    } else if (e < -2.5 * thr) {
      s -= 2; // farther than the plane along the ray = below the "floor"
    }
  }
  return s;
}

/** Weighted LS refit of the plane on its soft inliers. Returns null if degenerate. */
function refitPlane(p: [number, number, number], g: Grid): [number, number, number] | null {
  const { d, x, y, dLo, n, valid } = g;
  const minT = 0.5 * g.range;
  let cur = p;
  for (let it = 0; it < 3; it++) {
    let S1 = 0, Sx = 0, Sy = 0, Sxx = 0, Sxy = 0, Syy = 0, Sd = 0, Sxd = 0, Syd = 0;
    for (let i = 0; i < n; i++) {
      if (!valid[i]) continue;
      const pred = cur[0] * x[i] + cur[1] * y[i] + cur[2];
      const e = d[i] - pred;
      const t0 = pred - dLo;
      const thr = TAU * (t0 > minT ? t0 : minT) * 1.25;
      if (e >= thr || e <= -thr) continue;
      const u = e / thr;
      const w = (1 - u * u) * (1 - u * u);
      const xi = x[i], yi = y[i], di = d[i];
      S1 += w; Sx += w * xi; Sy += w * yi; Sxx += w * xi * xi; Sxy += w * xi * yi; Syy += w * yi * yi;
      Sd += w * di; Sxd += w * xi * di; Syd += w * yi * di;
    }
    const det = Sxx * (Syy * S1 - Sy * Sy) - Sxy * (Sxy * S1 - Sy * Sx) + Sx * (Sxy * Sy - Syy * Sx);
    if (!(Math.abs(det) > 1e-12) || S1 < 3) return null;
    const a = (Sxd * (Syy * S1 - Sy * Sy) - Sxy * (Syd * S1 - Sy * Sd) + Sx * (Syd * Sy - Syy * Sd)) / det;
    const b = (Sxx * (Syd * S1 - Sd * Sy) - Sxd * (Sxy * S1 - Sy * Sx) + Sx * (Sxy * Sd - Syd * Sx)) / det;
    const c = (Sxx * (Syy * Sd - Sy * Syd) - Sxy * (Sxy * Sd - Syd * Sx) + Sxd * (Sxy * Sy - Syy * Sx)) / det;
    cur = [a, b, c];
  }
  return cur;
}

interface PlaneHyp {
  p: [number, number, number];
  score: number;
}

function ransacFloorPlane(g: Grid, range: UpRange, pool: Int32Array, poolCount: number, rng: () => number, iterations: number): PlaneHyp[] {
  const { d, x, y, n, valid } = g;
  if (poolCount < 12) return [];
  // scoring subset: every other valid cell
  const sub = new Int32Array(n);
  let subCount = 0;
  const all = new Int32Array(n);
  let allCount = 0;
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    all[allCount++] = i;
    if ((allCount & 1) === 0) sub[subCount++] = i;
  }
  const best: PlaneHyp[] = [];
  const KEEP = 6;
  for (let it = 0; it < iterations; it++) {
    const i0 = pool[(rng() * poolCount) | 0];
    const i1 = pool[(rng() * poolCount) | 0];
    const i2 = pool[(rng() * poolCount) | 0];
    const x0 = x[i0], y0 = y[i0], d0 = d[i0];
    const ax = x[i1] - x0, ay = y[i1] - y0, ad = d[i1] - d0;
    const bx = x[i2] - x0, by = y[i2] - y0, bd = d[i2] - d0;
    const det = ax * by - ay * bx;
    if (Math.abs(det) < 1e-4) continue; // (near) collinear in the image
    const ppx = (ad * by - ay * bd) / det;
    const ppy = (ax * bd - ad * bx) / det;
    const ppz = d0 - ppx * x0 - ppy * y0;
    if (!feasible(ppx, ppy, ppz, g, range)) continue;
    const s = scorePlane(ppx, ppy, ppz, g, sub, subCount);
    if (best.length < KEEP || s > best[best.length - 1].score) {
      best.push({ p: [ppx, ppy, ppz], score: s });
      best.sort((a, b) => b.score - a.score);
      if (best.length > KEEP) best.pop();
    }
  }
  // refine + rescore on the full grid, dedupe
  const out: PlaneHyp[] = [];
  for (const h of best) {
    let p = h.p;
    const r = refitPlane(p, g);
    if (r && feasible(r[0], r[1], r[2], g, range)) p = r;
    const s = scorePlane(p[0], p[1], p[2], g, all, allCount);
    let dup = false;
    for (const o of out) {
      const dd = Math.abs(o.p[0] - p[0]) * 0.5 + Math.abs(o.p[1] - p[1]) * 0.4 + Math.abs(o.p[2] - p[2]);
      if (dd < 0.02 * g.range) { dup = true; break; }
    }
    if (!dup) out.push({ p, score: s });
  }
  out.sort((a, b) => b.score - a.score);
  return out.slice(0, 3);
}

/* ------------------------------------------------------------------ */
/* Step 2: search `up` on/near the floor family                         */
/* ------------------------------------------------------------------ */

interface FloorStats {
  Sw: number; Sd: number; Sdd: number;
  Sr: [number, number, number];
  Sdr: [number, number, number];
  /** symmetric 3x3: xx xy x1 yy y1 11 */
  M: [number, number, number, number, number, number];
  thrMean: number;
  frac: number;
  count: number;
}

function floorStats(p: [number, number, number], g: Grid): FloorStats {
  const { d, x, y, dLo, n, valid } = g;
  const minT = 0.5 * g.range;
  let Sw = 0, Sd = 0, Sdd = 0, Sx = 0, Sy = 0, Sdx = 0, Sdy = 0, Sxx = 0, Sxy = 0, Syy = 0, St = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    const pred = p[0] * x[i] + p[1] * y[i] + p[2];
    const e = d[i] - pred;
    const t0 = pred - dLo;
    const thr = TAU * (t0 > minT ? t0 : minT);
    if (e >= thr || e <= -thr) continue;
    const u = e / thr;
    const w = 1 - u * u;
    const xi = x[i], yi = y[i], di = d[i];
    Sw += w; Sd += w * di; Sdd += w * di * di; Sx += w * xi; Sy += w * yi; Sdx += w * di * xi; Sdy += w * di * yi;
    Sxx += w * xi * xi; Sxy += w * xi * yi; Syy += w * yi * yi; St += w * thr; cnt++;
  }
  return {
    Sw, Sd, Sdd,
    Sr: [Sx, Sy, Sw],
    Sdr: [Sdx, Sdy, Sd],
    M: [Sxx, Sxy, Sx, Syy, Sy, Sw],
    thrMean: Sw > 0 ? St / Sw : 1,
    frac: g.nValid ? cnt / g.nValid : 0,
    count: cnt,
  };
}

/** Closed-form LS line q = A d + B over the floor inliers for a given up. */
function lineFromStats(st: FloorStats, u: Vec3, fixB0: boolean): { A: number; B: number; e2: number } | null {
  const Sq = -(u[0] * st.Sr[0] + u[1] * st.Sr[1] + u[2] * st.Sr[2]);
  const Sdq = -(u[0] * st.Sdr[0] + u[1] * st.Sdr[1] + u[2] * st.Sdr[2]);
  const M = st.M;
  const Sqq =
    u[0] * u[0] * M[0] + 2 * u[0] * u[1] * M[1] + 2 * u[0] * u[2] * M[2] + u[1] * u[1] * M[3] + 2 * u[1] * u[2] * M[4] + u[2] * u[2] * M[5];
  let A: number, B: number, ss: number;
  if (fixB0) {
    if (!(st.Sdd > 0)) return null;
    A = Sdq / st.Sdd;
    B = 0;
    ss = Sqq - A * Sdq;
  } else {
    const dm = st.Sd / st.Sw;
    const qm = Sq / st.Sw;
    const vd = st.Sdd / st.Sw - dm * dm;
    if (!(vd > 1e-12)) return null;
    const cov = Sdq / st.Sw - dm * qm;
    A = cov / vd;
    B = qm - A * dm;
    ss = (Sqq / st.Sw - qm * qm - (cov * cov) / vd) * st.Sw;
  }
  if (!(A > 0)) return null;
  const varRes = Math.max(0, ss / st.Sw);
  const t = A * st.thrMean;
  return { A, B, e2: varRes / (t * t) };
}

/** Fraction-of-image score of cells whose surface normal is perpendicular to `u` (walls). */
function verticalScore(g: Grid, u: Vec3, A: number, B: number, sigma: number): number {
  const { px, py, pz, planar, n } = g;
  let s = 0;
  const is2 = 1 / (sigma * sigma);
  for (let i = 0; i < n; i++) {
    const w = planar[i];
    if (w < 0.05) continue;
    const mx = A * px[i];
    const my = A * py[i];
    const mz = A * pz[i] + B;
    const mm = mx * mx + my * my + mz * mz;
    if (mm < 1e-12) continue;
    const c = mx * u[0] + my * u[1] + mz * u[2];
    const c2 = (c * c) / mm;
    if (c2 * is2 > 9) continue;
    s += w * Math.exp(-c2 * is2);
  }
  return g.nValid ? s / g.nValid : 0;
}

interface RefSample {
  r0: Vec3; d0: number;
  r1: Vec3; d1: number;
  length: number;
}

function prepareRefs(raw: RawDepth, kFull: Intrinsics, refs: ReferenceMeasurement[] | undefined): RefSample[] {
  const out: RefSample[] = [];
  if (!refs) return out;
  const metric = raw.kind === 'metric';
  for (const ref of refs) {
    if (!(ref.length > 0)) continue;
    const s0 = sampleBilinear(raw, ref.p0[0], ref.p0[1], kFull.width, kFull.height);
    const s1 = sampleBilinear(raw, ref.p1[0], ref.p1[1], kFull.width, kFull.height);
    if (!isFinite(s0) || !isFinite(s1)) continue;
    if (metric && (s0 <= 0 || s1 <= 0)) continue;
    out.push({
      r0: [(ref.p0[0] - kFull.cx) / kFull.fx, (ref.p0[1] - kFull.cy) / kFull.fy, 1],
      d0: metric ? 1 / s0 : s0,
      r1: [(ref.p1[0] - kFull.cx) / kFull.fx, (ref.p1[1] - kFull.cy) / kFull.fy, 1],
      d1: metric ? 1 / s1 : s1,
      length: ref.length,
    });
  }
  return out;
}

/** Length of a reference with unit camera height. NaN if a point has non-positive depth. */
function refUnitLength(r: RefSample, A: number, B: number): number {
  const i0 = A * r.d0 + B;
  const i1 = A * r.d1 + B;
  if (!(i0 > 1e-6) || !(i1 > 1e-6)) return NaN;
  const z0 = 1 / i0;
  const z1 = 1 / i1;
  return Math.hypot(r.r0[0] * z0 - r.r1[0] * z1, r.r0[1] * z0 - r.r1[1] * z1, z0 - z1);
}

/** Spread (variance of log ratio) of the scale implied by the individual references; 0 if < 2. */
function refInconsistency(refs: RefSample[], A: number, B: number): number {
  if (refs.length < 2) return 0;
  let s = 0, ss = 0;
  for (const r of refs) {
    const l = refUnitLength(r, A, B);
    if (!(l > 0)) return 1;
    const v = Math.log(r.length / l);
    s += v;
    ss += v * v;
  }
  const m = s / refs.length;
  return Math.max(0, ss / refs.length - m * m);
}

/** Least-squares camera height from references (unit-height lengths l_k):  min Σ (h l_k - L_k)². */
function heightFromRefs(refs: RefSample[], A: number, B: number): number {
  let num = 0, den = 0;
  for (const r of refs) {
    const l = refUnitLength(r, A, B);
    if (!(l > 0)) continue;
    num += r.length * l;
    den += l * l;
  }
  return den > 0 ? num / den : NaN;
}

interface UpSearchCfg {
  prior?: Vec3;
  pitchMin: number;
  pitchMax: number;
  rollMin: number;
  rollMax: number;
  fixBeta0: boolean;
}

interface UpCandidate {
  up: Vec3;
  A: number;
  B: number;
  score: number;
  wall: number;
}

const SIGMA_VERT = 0.12;
/** Score penalty (in image-fraction units) for deviating 3° from the sensor up. */
const PRIOR_WEIGHT = 0.012;

function searchUp(g: Grid, hyp: PlaneHyp, cfg: UpSearchCfg, refs: RefSample[]): UpCandidate | null {
  const st = floorStats(hyp.p, g);
  if (st.count < 8 || !(st.Sw > 0)) return null;
  const p = hyp.p;
  const rollPlane = Math.atan2(-p[0], p[1]);
  const prior = cfg.prior;
  const priorPitch = prior ? pitchFromUp(prior) : 0;
  const priorRoll = prior ? rollFromUp(prior) : 0;
  const floorScore = Math.max(0, hyp.score) / Math.max(1, g.nValid);

  const evalUp = (pitch: number, roll: number): UpCandidate | null => {
    const up = upFromPitchRoll(pitch, roll);
    const line = lineFromStats(st, up, cfg.fixBeta0);
    if (!line) return null;
    const { A, B, e2 } = line;
    const far = A * g.dLo + B;
    if (!(far > 0)) return null;
    let s = floorScore * (1 - Math.min(1, e2));
    const wall = verticalScore(g, up, A, B, SIGMA_VERT);
    s += wall;
    const minFar = 0.05; // far point no farther than ~20 camera heights
    if (far < minFar) s -= 0.3 * (1 - far / minFar);
    if (refs.length >= 2) s -= 0.05 * Math.min(40, refInconsistency(refs, A, B) / (0.03 * 0.03));
    if (prior) {
      const dp = (pitch - priorPitch) / (3 * DEG);
      const dr = (roll - priorRoll) / (3 * DEG);
      s -= PRIOR_WEIGHT * (dp * dp + dr * dr);
    } else {
      const dp = (pitch - 8 * DEG) / (30 * DEG);
      const dr = roll / (6 * DEG);
      s -= 0.04 * (dp * dp + dr * dr);
    }
    return { up, A, B, score: s, wall };
  };

  let best: UpCandidate | null = null;
  let bestPitch = 0;
  let bestRoll = 0;
  const scan = (p0: number, p1: number, ps: number, r0: number, r1: number, rs: number) => {
    for (let pitch = p0; pitch <= p1 + 1e-9; pitch += ps) {
      if (pitch < cfg.pitchMin - 1e-9 || pitch > cfg.pitchMax + 1e-9) continue;
      for (let roll = r0; roll <= r1 + 1e-9; roll += rs) {
        if (roll < cfg.rollMin - 1e-9 || roll > cfg.rollMax + 1e-9) continue;
        const c = evalUp(pitch, roll);
        if (c && (!best || c.score > best.score)) {
          best = c;
          bestPitch = pitch;
          bestRoll = roll;
        }
      }
    }
  };
  if (prior) {
    scan(cfg.pitchMin, cfg.pitchMax, 1 * DEG, cfg.rollMin, cfg.rollMax, 1 * DEG);
  } else {
    const rc = Math.max(cfg.rollMin, Math.min(cfg.rollMax, rollPlane));
    scan(cfg.pitchMin, cfg.pitchMax, 2 * DEG, rc - 3 * DEG, rc + 3 * DEG, 1.5 * DEG);
  }
  if (!best) return null;
  let step = prior ? 1 * DEG : 2 * DEG;
  let rstep = prior ? 1 * DEG : 1.5 * DEG;
  for (let lvl = 0; lvl < 2; lvl++) {
    const ps = step / 4;
    const rs = rstep / 3;
    scan(bestPitch - step, bestPitch + step, ps, bestRoll - rstep, bestRoll + rstep, rs);
    step = ps;
    rstep = rs;
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Fixed-up 2-point RANSAC (sensor up trusted exactly)                  */
/* ------------------------------------------------------------------ */

function ransacLineFixedUp(g: Grid, up: Vec3, fixB0: boolean, rng: () => number, iterations: number): { A: number; B: number; score: number } | null {
  const { d, x, y, n, valid } = g;
  const idx = new Int32Array(n);
  const q = new Float32Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
    if (qi > MIN_Q) {
      q[m] = qi;
      idx[m++] = i;
    }
  }
  if (m < 8) return null;
  let best: { A: number; B: number; score: number } | null = null;
  for (let it = 0; it < iterations; it++) {
    const k0 = (rng() * m) | 0;
    let A: number, B: number;
    if (fixB0) {
      A = q[k0] / d[idx[k0]];
      B = 0;
    } else {
      const k1 = (rng() * m) | 0;
      const dd = d[idx[k0]] - d[idx[k1]];
      if (Math.abs(dd) < 0.02 * g.range) continue;
      A = (q[k0] - q[k1]) / dd;
      B = q[k0] - A * d[idx[k0]];
    }
    if (!(A > 0)) continue;
    if (!(A * g.dLo + B > 0)) continue;
    let s = 0;
    for (let k = 0; k < m; k++) {
      const pred = A * d[idx[k]] + B;
      const e = pred - q[k];
      const thr = TAU * (pred > 0.5 ? pred : 0.5);
      if (e < thr && e > -thr) {
        const u = e / thr;
        s += 1 - u * u;
      } else if (e < -2.5 * thr) s -= 2;
    }
    if (!best || s > best.score) best = { A, B, score: s };
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Step 3: final IRLS over below-horizon cells                          */
/* ------------------------------------------------------------------ */

interface FinalFit {
  A: number;
  B: number;
  inliers: number;
  candidates: number;
  /** rms relative height error (fraction of camera height) over inliers */
  rmsRel: number;
}

function inlierThr(pred: number): number {
  return TAU * (pred > 0.5 ? pred : 0.5);
}

function finalFit(g: Grid, up: Vec3, A0: number, B0: number, fixB0: boolean): FinalFit {
  const { d, x, y, n, valid } = g;
  let A = A0;
  let B = B0;
  const count = (): FinalFit => {
    let inl = 0, cand = 0, ss = 0;
    for (let i = 0; i < n; i++) {
      if (!valid[i]) continue;
      const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
      if (qi <= MIN_Q) continue;
      cand++;
      const pred = A * d[i] + B;
      if (!(pred > 0)) continue;
      const e = pred - qi;
      if (Math.abs(e) < inlierThr(pred)) {
        inl++;
        const hRel = e / pred;
        ss += hRel * hRel;
      }
    }
    return { A, B, inliers: inl, candidates: cand, rmsRel: inl ? Math.sqrt(ss / inl) : 0 };
  };
  const start = count();
  for (let it = 0; it < 4; it++) {
    let Sw = 0, Sd = 0, Sq = 0, Sdd = 0, Sdq = 0;
    for (let i = 0; i < n; i++) {
      if (!valid[i]) continue;
      const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
      if (qi <= MIN_Q) continue;
      const pred = A * d[i] + B;
      const e = pred - qi;
      const thr = inlierThr(pred) * 1.25;
      if (e >= thr || e <= -thr) continue;
      const u = e / thr;
      // residual is normalised by the threshold so near and far floor count alike
      const w = ((1 - u * u) * (1 - u * u)) / (thr * thr);
      const di = d[i];
      Sw += w; Sd += w * di; Sq += w * qi; Sdd += w * di * di; Sdq += w * di * qi;
    }
    if (!(Sw > 0)) break;
    let nA: number, nB: number;
    if (fixB0) {
      nA = Sdq / Sdd;
      nB = 0;
    } else {
      const det = Sw * Sdd - Sd * Sd;
      if (!(Math.abs(det) > 1e-12 * Sw * Sdd)) break;
      nA = (Sw * Sdq - Sd * Sq) / det;
      nB = (Sdd * Sq - Sd * Sdq) / det;
    }
    if (!(nA > 0) || !isFinite(nB)) break;
    A = nA;
    B = nB;
  }
  const end = count();
  if (end.inliers < start.inliers * 0.9) {
    A = A0;
    B = B0;
    return start;
  }
  return end;
}

/** Minimum fraction of the image that must be solid floor for the fit to be trusted. */
const MIN_SOLID_FLOOR = 0.02;

/**
 * Floor rays flatter than this (q = -(up·r), floor farther than 1/q camera heights) cannot
 * establish a floor on their own: the inlier tolerance is as large as q itself up there.
 */
const MIN_Q_SOLID = 0.1;

/**
 * Solid floor support: number of floor-inlier cells (q >= MIN_Q_SOLID) whose 3x3 neighbourhood is
 * (almost) all floor inliers, and the spread of q over them (a line fit needs a range of distances).
 */
function solidFloorCells(g: Grid, up: Vec3, A: number, B: number): { solid: number; qSpan: number } {
  const { d, x, y, n, valid, gw, gh } = g;
  const inl = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
    if (qi < MIN_Q_SOLID) continue;
    const pred = A * d[i] + B;
    if (pred > 0 && Math.abs(pred - qi) < inlierThr(pred)) inl[i] = 1;
  }
  const qs: number[] = [];
  for (let gy = 0; gy < gh; gy++)
    for (let gx = 0; gx < gw; gx++) {
      const i = gy * gw + gx;
      if (!inl[i]) continue;
      let c = 0, t = 0;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = gy + oy;
        if (yy < 0 || yy >= gh) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const xx = gx + ox;
          if (xx < 0 || xx >= gw) continue;
          t++;
          c += inl[yy * gw + xx];
        }
      }
      if (c >= t - 1) qs.push(-(up[0] * x[i] + up[1] * y[i] + up[2]));
    }
  qs.sort((p, q) => p - q);
  const m = qs.length;
  return { solid: m, qSpan: m ? qs[Math.floor(0.9 * (m - 1))] - qs[Math.floor(0.1 * (m - 1))] : 0 };
}

/** Re-fit A with the far 0.5-percentile pinned to inverse depth `farInv` (unit-height units). */
function constrainedFit(g: Grid, up: Vec3, A0: number, B0: number, farInv: number): { A: number; B: number } {
  const { d, x, y, n, valid } = g;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
    if (qi <= MIN_Q) continue;
    const pred = A0 * d[i] + B0;
    const e = pred - qi;
    const thr = inlierThr(pred) * 1.5;
    if (e >= thr || e <= -thr) continue;
    const dd = d[i] - g.dLo;
    num += (qi - farInv) * dd;
    den += dd * dd;
  }
  let A = den > 0 ? num / den : A0;
  if (!(A > 0)) A = Math.max(A0, 1e-6);
  return { A, B: farInv - A * g.dLo };
}

/* ------------------------------------------------------------------ */
/* Fallback when there is no floor consensus                           */
/* ------------------------------------------------------------------ */

/**
 * Generic indoor prior used when no floor can be found (so the bottom of the image is NOT
 * floor either): nearest content ~0.8 m, farthest ~6 m, for a 1.45 m camera height.
 */
function fallbackLine(g: Grid, fixB0: boolean): { A: number; B: number } {
  const nearInv = ASSUMED_CAMERA_HEIGHT / 0.8;
  const farInv = ASSUMED_CAMERA_HEIGHT / 6;
  if (fixB0) {
    // metric model: keep its own shape, put the median content at ~2.5 m
    const mid = (g.dLo + g.dHi) / 2 || 1;
    return { A: ASSUMED_CAMERA_HEIGHT / 2.5 / mid, B: 0 };
  }
  const A = (nearInv - farInv) / g.range;
  return { A, B: farInv - A * g.dLo };
}

/* ------------------------------------------------------------------ */
/* Joint polish with references                                        */
/* ------------------------------------------------------------------ */

function polishWithRefs(g: Grid, up: Vec3, A0: number, B0: number, refs: RefSample[], fixedHeight: number | undefined): { A: number; B: number } {
  // floor inliers at the starting point (fixed set)
  const { d, x, y, n, valid } = g;
  const fd: number[] = [];
  const fq: number[] = [];
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    const qi = -(up[0] * x[i] + up[1] * y[i] + up[2]);
    if (qi <= MIN_Q) continue;
    const pred = A0 * d[i] + B0;
    if (Math.abs(pred - qi) < inlierThr(pred)) {
      fd.push(d[i]);
      fq.push(qi);
    }
  }
  const nf = fd.length;
  const cost = (lnA: number, beta: number): number => {
    const A = Math.exp(lnA);
    const B = A * beta;
    if (!(A * g.dLo + B > 0)) return 1e9;
    let cf = 0;
    for (let i = 0; i < nf; i++) {
      const pred = A * fd[i] + B;
      const e = (pred - fq[i]) / inlierThr(fq[i]);
      cf += e * e;
    }
    cf = nf ? cf / nf : 0;
    let h = fixedHeight;
    if (h === undefined) {
      let s = 0, c = 0;
      for (const r of refs) {
        const l = refUnitLength(r, A, B);
        if (!(l > 0)) return 1e9;
        s += Math.log(r.length / l);
        c++;
      }
      h = Math.exp(s / c);
    }
    let cr = 0;
    for (const r of refs) {
      const l = refUnitLength(r, A, B);
      if (!(l > 0)) return 1e9;
      const e = Math.log((h * l) / r.length) / 0.015;
      cr += e * e;
    }
    return cf + cr / refs.length;
  };
  // Nelder–Mead in (ln A, beta)
  const b0 = B0 / A0;
  const sB = 0.05 * g.range;
  let pts: [number, number, number][] = [
    [Math.log(A0), b0, 0],
    [Math.log(A0) + 0.05, b0, 0],
    [Math.log(A0), b0 + sB, 0],
  ];
  for (const p of pts) p[2] = cost(p[0], p[1]);
  for (let it = 0; it < 120; it++) {
    pts.sort((a, b) => a[2] - b[2]);
    const [bst, mid, wst] = pts;
    if (Math.abs(wst[2] - bst[2]) < 1e-9 * (1 + Math.abs(bst[2]))) break;
    const cx = (bst[0] + mid[0]) / 2;
    const cy = (bst[1] + mid[1]) / 2;
    const rx = 2 * cx - wst[0];
    const ry = 2 * cy - wst[1];
    const fr = cost(rx, ry);
    if (fr < bst[2]) {
      const ex = 3 * cx - 2 * wst[0];
      const ey = 3 * cy - 2 * wst[1];
      const fe = cost(ex, ey);
      pts[2] = fe < fr ? [ex, ey, fe] : [rx, ry, fr];
    } else if (fr < mid[2]) {
      pts[2] = [rx, ry, fr];
    } else {
      const kx = (cx + wst[0]) / 2;
      const ky = (cy + wst[1]) / 2;
      const fk = cost(kx, ky);
      if (fk < wst[2]) pts[2] = [kx, ky, fk];
      else {
        pts = [bst, [(bst[0] + mid[0]) / 2, (bst[1] + mid[1]) / 2, 0], [(bst[0] + wst[0]) / 2, (bst[1] + wst[1]) / 2, 0]];
        pts[1][2] = cost(pts[1][0], pts[1][1]);
        pts[2][2] = cost(pts[2][0], pts[2][1]);
      }
    }
  }
  pts.sort((a, b) => a[2] - b[2]);
  const A = Math.exp(pts[0][0]);
  const B = A * pts[0][1];
  if (!(A > 0) || !isFinite(B) || pts[0][2] >= 1e9) return { A: A0, B: B0 };
  return { A, B };
}

/* ------------------------------------------------------------------ */
/* THE CORE SOLVE                                                      */
/* ------------------------------------------------------------------ */

/**
 * Find a, b (and upCam, cameraHeight) so that raw -> metric depth. See the file header for
 * the method. `intrinsics` may describe the original photo (any size): it is rescaled to
 * the raw map. Reference points are in the pixel space of `intrinsics`.
 *
 * Scale: opts.cameraHeight ('user-height') > opts.references ('reference-measurement') >
 * metric model as is ('metric-model', kind 'metric' only) > 1.45 m ('assumed-height').
 */
export function solveCalibration(raw: RawDepth, intrinsics: Intrinsics, opts: SolveOptions = {}): CalibrationResult {
  const metric = raw.kind === 'metric';
  const k = scaleIntrinsics(intrinsics, raw.width, raw.height);
  const g = buildGrid(raw, k);
  const rng = makeRng(0x5eed1234);
  const refs = prepareRefs(raw, intrinsics, opts.references);
  const prior = opts.upCam ? normalize(opts.upCam) : undefined;
  const refine = opts.refineUp !== false;

  let up: Vec3 | null = null;
  let A = 0;
  let B = 0;
  let wall = 0;
  let found = false;

  if (g.nValid >= 30 && g.range > 1e-8) {
    if (prior && !refine) {
      const line = ransacLineFixedUp(g, prior, metric, rng, 400);
      if (line && line.score > 0) {
        up = prior;
        A = line.A;
        B = line.B;
        found = true;
        wall = verticalScore(g, up, A, B, SIGMA_VERT);
      }
    } else {
      const priorPitch = prior ? pitchFromUp(prior) : 0;
      const priorRoll = prior ? rollFromUp(prior) : 0;
      const range: UpRange = prior
        ? { pitchMin: priorPitch - 9 * DEG, pitchMax: Math.min(priorPitch + 9 * DEG, 88 * DEG), rollCenter: priorRoll, rollTol: 10 * DEG, fixBeta0: metric }
        : { pitchMin: -38 * DEG, pitchMax: 78 * DEG, rollCenter: 0, rollTol: 12 * DEG, fixBeta0: metric };
      // sampling pool: rays below the prior horizon, or the lower 70 % of the image
      const pool = new Int32Array(g.n);
      let pc = 0;
      for (let i = 0; i < g.n; i++) {
        if (!g.valid[i]) continue;
        if (prior) {
          if (-(prior[0] * g.x[i] + prior[1] * g.y[i] + prior[2]) > -0.1) pool[pc++] = i;
        } else if (((i / g.gw) | 0) >= g.gh * 0.3) pool[pc++] = i;
      }
      const hyps = ransacFloorPlane(g, range, pool, pc, rng, 1200);
      const cfg: UpSearchCfg = prior
        ? { prior, pitchMin: Math.max(priorPitch - 6 * DEG, -89 * DEG), pitchMax: Math.min(priorPitch + 6 * DEG, 89 * DEG), rollMin: priorRoll - 6 * DEG, rollMax: priorRoll + 6 * DEG, fixBeta0: metric }
        : { pitchMin: -35 * DEG, pitchMax: 75 * DEG, rollMin: -8 * DEG, rollMax: 8 * DEG, fixBeta0: metric };
      let best: UpCandidate | null = null;
      for (const h of hyps) {
        if (h.score <= 0) continue;
        let c: UpCandidate | null;
        if (metric && !prior) {
          // no shift ambiguity: the plane normal IS up
          const nrm = Math.hypot(h.p[0], h.p[1], h.p[2]);
          const u: Vec3 = [-h.p[0] / nrm, -h.p[1] / nrm, -h.p[2] / nrm];
          c = { up: u, A: 1 / nrm, B: 0, score: h.score / g.nValid, wall: 0 };
        } else {
          c = searchUp(g, h, cfg, refs);
        }
        if (c && (!best || c.score > best.score)) best = c;
      }
      if (best) {
        up = best.up;
        A = best.A;
        B = best.B;
        wall = best.wall;
        found = true;
      }
    }
  }

  if (found && up) {
    const fit = finalFit(g, up, A, B, metric);
    A = fit.A;
    B = fit.B;
    // a real floor is a solid region, not a thin ring of coincidental inliers
    const { solid, qSpan } = solidFloorCells(g, up, A, B);
    if (fit.inliers < 12 || solid < Math.max(12, MIN_SOLID_FLOOR * g.nValid) || qSpan < 0.06) found = false;
  }
  let fallback = false;
  if (!found || !up) {
    fallback = true;
    up = prior ?? upFromPitchRoll(0, 0);
    const fb = fallbackLine(g, metric);
    A = fb.A;
    B = fb.B;
  }

  // ---- scale -------------------------------------------------------------
  let h = ASSUMED_CAMERA_HEIGHT;
  let scaleSource: DepthCalibration['scaleSource'] = 'assumed-height';
  const userH = opts.cameraHeight !== undefined && opts.cameraHeight > 0 ? opts.cameraHeight : undefined;
  const provisionalH = (): number => {
    if (userH !== undefined) return userH;
    const hr = refs.length ? heightFromRefs(refs, A, B) : NaN;
    if (hr > 0 && isFinite(hr)) return hr;
    return metric ? A : ASSUMED_CAMERA_HEIGHT;
  };

  // positivity / far guard (relative only): far 0.5-percentile no farther than MAX_FAR_DEPTH
  if (!metric) {
    const farInv = provisionalH() / MAX_FAR_DEPTH;
    if (!(A * g.dLo + B >= farInv)) {
      const c = fallback ? { A, B: farInv - A * g.dLo } : constrainedFit(g, up, A, B, farInv);
      A = c.A;
      B = c.B;
    }
  }
  if (!metric && refs.length >= 2 && !fallback) {
    const p = polishWithRefs(g, up, A, B, refs, userH);
    A = p.A;
    B = p.B;
  }
  if (userH !== undefined) {
    h = userH;
    scaleSource = 'user-height';
  } else {
    const hr = refs.length ? heightFromRefs(refs, A, B) : NaN;
    if (hr > 0 && isFinite(hr)) {
      h = hr;
      scaleSource = 'reference-measurement';
    } else if (metric) {
      h = A; // a = 1: trust the metric model
      scaleSource = 'metric-model';
    }
  }

  // diagnostics at the final (A,B)
  let inliers = 0;
  let candidates = 0;
  let rmsRel = 0;
  if (!fallback) {
    let ss = 0;
    for (let i = 0; i < g.n; i++) {
      if (!g.valid[i]) continue;
      const qi = -(up[0] * g.x[i] + up[1] * g.y[i] + up[2]);
      if (qi <= MIN_Q) continue;
      candidates++;
      const pred = A * g.d[i] + B;
      if (!(pred > 0)) continue;
      const e = pred - qi;
      if (Math.abs(e) < inlierThr(pred)) {
        inliers++;
        ss += (e / pred) * (e / pred);
      }
    }
    rmsRel = inliers ? Math.sqrt(ss / inliers) : 0;
  }

  const a = metric ? h / A : A / h;
  const b = metric ? 0 : B / h;
  return {
    kind: raw.kind,
    a,
    b,
    upCam: up,
    cameraHeight: h,
    floorConfidence: fallback || !candidates ? 0 : inliers / candidates,
    scaleSource,
    floorFraction: fallback ? 0 : inliers / Math.max(1, g.nValid),
    pitch: pitchFromUp(up),
    roll: rollFromUp(up),
    fallback,
    floorRms: rmsRel * h,
    wallFraction: wall,
    unitA: A,
    unitB: B,
  };
}

/* ------------------------------------------------------------------ */
/* Applying a calibration                                              */
/* ------------------------------------------------------------------ */

export const MIN_DEPTH = 0.05;
export const MAX_DEPTH = 60;

/** Raw network value -> metric z-depth (metres), clamped to [0.05, 60]. NaN stays NaN. */
export function rawToMetric(rawValue: number, calib: DepthCalibration): number {
  if (rawValue !== rawValue) return NaN;
  let z: number;
  if (calib.kind === 'metric') z = calib.a * rawValue;
  else {
    const inv = calib.a * rawValue + calib.b;
    z = inv > 1 / MAX_DEPTH ? 1 / inv : MAX_DEPTH;
  }
  return z < MIN_DEPTH ? MIN_DEPTH : z > MAX_DEPTH ? MAX_DEPTH : z;
}

/** Metric z-depth map at the resolution of raw, clamped to [0.05, 60]. */
export function toMetricDepth(raw: RawDepth, calib: DepthCalibration): FloatImage {
  const n = raw.width * raw.height;
  const out = new Float32Array(n);
  const src = raw.data;
  const a = calib.a;
  const b = calib.b;
  if (calib.kind === 'metric') {
    for (let i = 0; i < n; i++) {
      const z = a * src[i];
      out[i] = z !== z ? NaN : z < MIN_DEPTH ? MIN_DEPTH : z > MAX_DEPTH ? MAX_DEPTH : z;
    }
  } else {
    const minInv = 1 / MAX_DEPTH;
    for (let i = 0; i < n; i++) {
      const inv = a * src[i] + b;
      if (inv !== inv) {
        out[i] = NaN;
        continue;
      }
      const z = inv > minInv ? 1 / inv : MAX_DEPTH;
      out[i] = z < MIN_DEPTH ? MIN_DEPTH : z;
    }
  }
  return { width: raw.width, height: raw.height, data: out };
}

/**
 * Mask (255 = floor) at raw resolution of the pixels consistent with the calibrated floor
 * plane: |height above floor| < tol * max(1, z / 3 m)   (tol default 0.06 m).
 */
export function floorMask(raw: RawDepth, intrinsics: Intrinsics, calib: DepthCalibration, tol = 0.06): GrayImage {
  const W = raw.width;
  const H = raw.height;
  const k = scaleIntrinsics(intrinsics, W, H);
  const out = new Uint8Array(W * H);
  const up = calib.upCam;
  const h = calib.cameraHeight;
  const src = raw.data;
  const metric = calib.kind === 'metric';
  for (let v = 0; v < H; v++) {
    const ry = (v + 0.5 - k.cy) / k.fy;
    const base = up[1] * ry + up[2];
    for (let u = 0; u < W; u++) {
      const s = up[0] * ((u + 0.5 - k.cx) / k.fx) + base; // up · r
      if (s >= 0) continue;
      const rv = src[v * W + u];
      let z: number;
      if (metric) z = calib.a * rv;
      else {
        const inv = calib.a * rv + calib.b;
        if (!(inv > 1 / MAX_DEPTH)) continue;
        z = 1 / inv;
      }
      if (!(z > 0)) continue;
      const height = s * z + h;
      const t = tol * (z > 3 ? z / 3 : 1);
      if (height < t && height > -t) out[v * W + u] = 255;
    }
  }
  return { width: W, height: H, data: out };
}
