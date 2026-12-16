/**
 * Low-level image routines for the live tracker: box pyramid, Shi–Tomasi corners with grid bucketing,
 * pyramidal Lucas–Kanade. All coordinates in THIS file are "index" coordinates (pixel i has its centre
 * at x = i); the public API converts to the project convention (centre at i + 0.5).
 */
import type { GrayImage } from '../core/types';

export interface Pyramid {
  levels: GrayImage[];
}

/** 2×2 box-filter pyramid. Level 0 is `img` itself (not copied). */
export function buildPyramid(img: GrayImage, nLevels: number): Pyramid {
  const levels: GrayImage[] = [img];
  let cur = img;
  for (let l = 1; l < nLevels; l++) {
    const w = cur.width >> 1;
    const h = cur.height >> 1;
    if (w < 16 || h < 16) break;
    const out = new Uint8Array(w * h);
    const src = cur.data;
    const sw = cur.width;
    for (let y = 0; y < h; y++) {
      let i0 = 2 * y * sw;
      let i1 = i0 + sw;
      const o = y * w;
      for (let x = 0; x < w; x++, i0 += 2, i1 += 2) {
        out[o + x] = (src[i0] + src[i0 + 1] + src[i1] + src[i1 + 1] + 2) >> 2;
      }
    }
    cur = { width: w, height: h, data: out };
    levels.push(cur);
  }
  return { levels };
}

/** Box blur with a (2r+1)² window (separable running sums), edges clamped. */
export function boxBlur(img: GrayImage, r: number): GrayImage {
  const { width: w, height: h, data } = img;
  const tmp = new Uint16Array(w * h);
  const out = new Uint8Array(w * h);
  const win = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0;
    for (let k = -r; k <= r; k++) s += data[row + (k < 0 ? 0 : k >= w ? w - 1 : k)];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = s;
      const a = x - r;
      const b = x + r + 1;
      s += data[row + (b >= w ? w - 1 : b)] - data[row + (a < 0 ? 0 : a)];
    }
  }
  const norm = 1 / (win * win);
  const col = new Float64Array(w);
  for (let k = -r; k <= r; k++) {
    const row = (k < 0 ? 0 : k >= h ? h - 1 : k) * w;
    for (let x = 0; x < w; x++) col[x] += tmp[row + x];
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) out[row + x] = (col[x] * norm + 0.5) | 0;
    const a = y - r;
    const b = y + r + 1;
    const ra = (a < 0 ? 0 : a) * w;
    const rb = (b >= h ? h - 1 : b) * w;
    for (let x = 0; x < w; x++) col[x] += tmp[rb + x] - tmp[ra + x];
  }
  return { width: w, height: h, data: out };
}

/** Bilinear resize (used for the descriptor scale pyramid). */
export function resizeGray(img: GrayImage, w: number, h: number): GrayImage {
  const out = new Uint8Array(w * h);
  const sx = img.width / w;
  const sy = img.height / h;
  const d = img.data;
  const W = img.width;
  const H = img.height;
  for (let y = 0; y < h; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    if (fy < 0) fy = 0;
    if (fy > H - 1.001) fy = H - 1.001;
    const y0 = fy | 0;
    const ty = fy - y0;
    for (let x = 0; x < w; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      if (fx < 0) fx = 0;
      if (fx > W - 1.001) fx = W - 1.001;
      const x0 = fx | 0;
      const tx = fx - x0;
      const i = y0 * W + x0;
      out[y * w + x] = ((d[i] * (1 - tx) + d[i + 1] * tx) * (1 - ty) + (d[i + W] * (1 - tx) + d[i + W + 1] * tx) * ty + 0.5) | 0;
    }
  }
  return { width: w, height: h, data: out };
}

/* ------------------------------------------------------------------ */
/* Corner detection                                                    */
/* ------------------------------------------------------------------ */

export interface CornerScratch {
  n: number;
  a: Float32Array;
  b: Float32Array;
  c: Float32Array;
  t: Float32Array;
  score: Float32Array;
}
function scratchFor(n: number, s?: CornerScratch): CornerScratch {
  if (s && s.n === n) return s;
  return { n, a: new Float32Array(n), b: new Float32Array(n), c: new Float32Array(n), t: new Float32Array(n), score: new Float32Array(n) };
}

function boxSum5(src: Float32Array, tmp: Float32Array, w: number, h: number): void {
  // horizontal 5-tap sum into tmp, vertical 5-tap back into src (borders left untouched / zero)
  for (let y = 0; y < h; y++) {
    const r = y * w;
    let s = src[r] + src[r + 1] + src[r + 2] + src[r + 3] + src[r + 4];
    tmp[r] = 0;
    tmp[r + 1] = 0;
    for (let x = 2; x < w - 2; x++) {
      tmp[r + x] = s;
      s += src[r + x + 3] - src[r + x - 2];
    }
    tmp[r + w - 2] = 0;
    tmp[r + w - 1] = 0;
  }
  const w2 = 2 * w;
  for (let y = 2; y < h - 2; y++) {
    const r = y * w;
    for (let x = 0; x < w; x++) {
      const i = r + x;
      src[i] = tmp[i - w2] + tmp[i - w] + tmp[i] + tmp[i + w] + tmp[i + w2];
    }
  }
}

/**
 * Shi–Tomasi (minimum-eigenvalue) corner response of a gray image, 5×5 structure-tensor window.
 * Returns the score image (per-pixel average over the window, in squared gray levels); borders are 0.
 */
export function cornerScores(img: GrayImage, scratch?: CornerScratch): CornerScratch {
  const { width: w, height: h, data } = img;
  const n = w * h;
  const s = scratchFor(n, scratch);
  const { a, b, c, t, score } = s;
  a.fill(0);
  b.fill(0);
  c.fill(0);
  for (let y = 1; y < h - 1; y++) {
    const r = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = r + x;
      const gx = data[i + 1] - data[i - 1];
      const gy = data[i + w] - data[i - w];
      a[i] = gx * gx;
      b[i] = gx * gy;
      c[i] = gy * gy;
    }
  }
  boxSum5(a, t, w, h);
  boxSum5(b, t, w, h);
  boxSum5(c, t, w, h);
  score.fill(0);
  const k = 1 / (25 * 4);
  for (let y = 3; y < h - 3; y++) {
    const r = y * w;
    for (let x = 3; x < w - 3; x++) {
      const i = r + x;
      const A = a[i];
      const C = c[i];
      const B = b[i];
      const hd = 0.5 * (A - C);
      score[i] = (0.5 * (A + C) - Math.sqrt(hd * hd + B * B)) * k;
    }
  }
  return s;
}

export interface Corner {
  x: number;
  y: number;
  score: number;
}

/**
 * Pick corners from a score image with grid bucketing: at most one corner per `cell`×`cell` px bucket,
 * buckets flagged in `occupied` (cols×rows, row-major; may be omitted) are skipped. Strongest first.
 */
export function pickCorners(
  score: Float32Array, w: number, h: number, cell: number, maxCount: number, minScore: number, border: number,
  occupied?: Uint8Array,
): Corner[] {
  const cols = Math.ceil(w / cell);
  const rows = Math.ceil(h / cell);
  const out: Corner[] = [];
  for (let cy = 0; cy < rows; cy++) {
    const y0 = Math.max(border, cy * cell);
    const y1 = Math.min(h - border, (cy + 1) * cell);
    for (let cx = 0; cx < cols; cx++) {
      if (occupied && occupied[cy * cols + cx]) continue;
      const x0 = Math.max(border, cx * cell);
      const x1 = Math.min(w - border, (cx + 1) * cell);
      let best = minScore;
      let bx = -1;
      let by = -1;
      for (let y = y0; y < y1; y++) {
        const r = y * w;
        for (let x = x0; x < x1; x++) {
          const v = score[r + x];
          if (v > best) {
            best = v;
            bx = x;
            by = y;
          }
        }
      }
      if (bx >= 0) out.push({ x: bx, y: by, score: best });
    }
  }
  out.sort((p, q) => q.score - p.score);
  if (out.length > maxCount) out.length = maxCount;
  return out;
}

/* ------------------------------------------------------------------ */
/* Lucas–Kanade                                                        */
/* ------------------------------------------------------------------ */

export interface LKResult {
  x: number;
  y: number;
  /** Mean absolute gray-level residual of the final patch (after removing the mean offset). */
  err: number;
  ok: boolean;
}

const R_WIN = 5;
const WIN = 2 * R_WIN + 1;
const NPIX = WIN * WIN;
const EXT = WIN + 2;
const tplExt = new Float32Array(EXT * EXT);
const tpl = new Float32Array(NPIX);
const tgx = new Float32Array(NPIX);
const tgy = new Float32Array(NPIX);

/** Half-size of the LK window in pixels. */
export const LK_RADIUS = R_WIN;

/**
 * Track one point from pyramid A (position ax, ay) into pyramid B, starting from the guess (gx, gy),
 * coarse-to-fine from `topLevel` down to level 0. Mean-compensated (robust to exposure changes).
 */
export function lkTrack(A: Pyramid, B: Pyramid, ax: number, ay: number, gx: number, gy: number, topLevel: number, out: LKResult, maxIter = 12): void {
  const nL = Math.min(A.levels.length, B.levels.length);
  const top = Math.min(topLevel, nL - 1);
  // flow at full resolution, refined level by level
  let fx = gx - ax;
  let fy = gy - ay;
  let err = 1e9;
  let ok = false;
  for (let l = top; l >= 0; l--) {
    const s = 1 / (1 << l);
    const off = 0.5 * (1 - s); // index coords: x_l = (x_0 + 0.5) * s - 0.5
    const pa = A.levels[l];
    const pb = B.levels[l];
    const w = pa.width;
    const h = pa.height;
    const px = ax * s - off;
    const py = ay * s - off;
    const lim = R_WIN + 2;
    if (px < lim || py < lim || px > w - 1 - lim || py > h - 1 - lim) {
      if (l === 0) ok = false;
      continue; // patch does not fit at this level: keep the guess
    }
    // template with a 1px rim (for central-difference gradients)
    const da = pa.data;
    {
      const x0 = Math.floor(px);
      const y0 = Math.floor(py);
      const tx = px - x0;
      const ty = py - y0;
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      let k = 0;
      for (let yy = -R_WIN - 1; yy <= R_WIN + 1; yy++) {
        let i = (y0 + yy) * w + x0 - R_WIN - 1;
        for (let xx = 0; xx < EXT; xx++, i++, k++) {
          tplExt[k] = da[i] * w00 + da[i + 1] * w10 + da[i + w] * w01 + da[i + w + 1] * w11;
        }
      }
    }
    let gxx = 0;
    let gxy = 0;
    let gyy = 0;
    for (let yy = 0, k = 0; yy < WIN; yy++) {
      let i = (yy + 1) * EXT + 1;
      for (let xx = 0; xx < WIN; xx++, i++, k++) {
        const ix = 0.5 * (tplExt[i + 1] - tplExt[i - 1]);
        const iy = 0.5 * (tplExt[i + EXT] - tplExt[i - EXT]);
        tpl[k] = tplExt[i];
        tgx[k] = ix;
        tgy[k] = iy;
        gxx += ix * ix;
        gxy += ix * iy;
        gyy += iy * iy;
      }
    }
    const det = gxx * gyy - gxy * gxy;
    const minEig = 0.5 * (gxx + gyy) - Math.sqrt(0.25 * (gxx - gyy) * (gxx - gyy) + gxy * gxy);
    if (!(det > 1e-6) || minEig < NPIX * 0.5) {
      if (l === 0) ok = false;
      continue;
    }
    const idet = 1 / det;
    const db = pb.data;
    let qx = px + fx * s;
    let qy = py + fy * s;
    let levelOk = true;
    for (let it = 0; it < maxIter; it++) {
      if (qx < R_WIN + 1 || qy < R_WIN + 1 || qx > w - 2 - R_WIN || qy > h - 2 - R_WIN) {
        levelOk = false;
        break;
      }
      const x0 = Math.floor(qx);
      const y0 = Math.floor(qy);
      const tx = qx - x0;
      const ty = qy - y0;
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      let bx = 0;
      let by = 0;
      let sd = 0;
      let sgx = 0;
      let sgy = 0;
      let sabs = 0;
      let k = 0;
      for (let yy = -R_WIN; yy <= R_WIN; yy++) {
        let i = (y0 + yy) * w + x0 - R_WIN;
        for (let xx = 0; xx < WIN; xx++, i++, k++) {
          const v = db[i] * w00 + db[i + 1] * w10 + db[i + w] * w01 + db[i + w + 1] * w11;
          const d = tpl[k] - v;
          sd += d;
          bx += d * tgx[k];
          by += d * tgy[k];
          sgx += tgx[k];
          sgy += tgy[k];
          sabs += d < 0 ? -d : d;
        }
      }
      // remove the mean intensity offset (gain/exposure changes between frames)
      const md = sd / NPIX;
      bx -= md * sgx;
      by -= md * sgy;
      const dx = (gyy * bx - gxy * by) * idet;
      const dy = (gxx * by - gxy * bx) * idet;
      qx += dx;
      qy += dy;
      if (l === 0) err = sabs / NPIX - Math.abs(md);
      if (dx * dx + dy * dy < 0.0009) break;
    }
    if (!levelOk) {
      if (l === 0) ok = false;
      continue;
    }
    fx = (qx - px) / s;
    fy = (qy - py) / s;
    if (l === 0) ok = true;
  }
  out.x = ax + fx;
  out.y = ay + fy;
  out.err = err;
  out.ok = ok && err === err;
}
