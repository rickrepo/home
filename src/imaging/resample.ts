import type { RgbaImage, GrayImage, FloatImage, Rect } from '../core/types';

interface Taps {
  /** taps per output sample */
  k: number;
  idx: Int32Array;
  wgt: Float32Array;
}

/** Resampling taps for one axis: box (area) filter when shrinking, bilinear when enlarging. */
function makeTaps(n: number, m: number): Taps {
  if (m < n) {
    const scale = n / m;
    const k = Math.ceil(scale) + 1;
    const idx = new Int32Array(m * k);
    const wgt = new Float32Array(m * k);
    for (let i = 0; i < m; i++) {
      const a = i * scale;
      const b = Math.min(n, (i + 1) * scale);
      const j0 = Math.floor(a);
      let t = 0;
      let sum = 0;
      for (let j = j0; j < n && j < b && t < k; j++, t++) {
        const ov = Math.min(b, j + 1) - Math.max(a, j);
        if (ov <= 0) {
          t--;
          continue;
        }
        idx[i * k + t] = j;
        wgt[i * k + t] = ov;
        sum += ov;
      }
      if (sum > 0) for (let q = 0; q < t; q++) wgt[i * k + q] /= sum;
      else {
        idx[i * k] = Math.min(n - 1, j0);
        wgt[i * k] = 1;
        t = 1;
      }
      for (; t < k; t++) idx[i * k + t] = idx[i * k];
    }
    return { k, idx, wgt };
  }
  const idx = new Int32Array(m * 2);
  const wgt = new Float32Array(m * 2);
  const scale = n / m;
  for (let i = 0; i < m; i++) {
    const c = (i + 0.5) * scale - 0.5;
    let j0 = Math.floor(c);
    let f = c - j0;
    let j1 = j0 + 1;
    if (j0 < 0) {
      j0 = 0;
      f = 0;
    }
    if (j1 > n - 1) j1 = n - 1;
    if (j0 > n - 1) j0 = n - 1;
    idx[i * 2] = j0;
    idx[i * 2 + 1] = j1;
    wgt[i * 2] = 1 - f;
    wgt[i * 2 + 1] = f;
  }
  return { k: 2, idx, wgt };
}

/** Separable resample of an interleaved `ch`-channel buffer. Returns Float32Array. */
function resampleInterleaved(
  src: ArrayLike<number>,
  w: number,
  h: number,
  ch: number,
  W: number,
  H: number,
): Float32Array {
  const tx = makeTaps(w, W);
  const ty = makeTaps(h, H);
  const tmp = new Float32Array(W * h * ch);
  const kx = tx.k;
  for (let y = 0; y < h; y++) {
    const so = y * w * ch;
    const to = y * W * ch;
    for (let X = 0; X < W; X++) {
      const tb = X * kx;
      for (let c = 0; c < ch; c++) {
        let acc = 0;
        for (let t = 0; t < kx; t++) acc += src[so + tx.idx[tb + t] * ch + c] * tx.wgt[tb + t];
        tmp[to + X * ch + c] = acc;
      }
    }
  }
  const out = new Float32Array(W * H * ch);
  const ky = ty.k;
  const rowLen = W * ch;
  for (let Y = 0; Y < H; Y++) {
    const oo = Y * rowLen;
    const tb = Y * ky;
    for (let t = 0; t < ky; t++) {
      const wt = ty.wgt[tb + t];
      if (wt === 0) continue;
      const so = ty.idx[tb + t] * rowLen;
      for (let i = 0; i < rowLen; i++) out[oo + i] += tmp[so + i] * wt;
    }
  }
  return out;
}

function checkSize(width: number, height: number): void {
  if (!(width >= 0) || !(height >= 0) || width !== Math.floor(width) || height !== Math.floor(height)) {
    throw new Error(`invalid target size ${width}x${height}`);
  }
}

/** Area-average when downscaling, bilinear when upscaling. Alpha-aware (colour is alpha weighted). */
export function resizeRgba(src: RgbaImage, width: number, height: number): RgbaImage {
  checkSize(width, height);
  const { width: w, height: h, data } = src;
  if (width === w && height === h) return { width, height, data: new Uint8ClampedArray(data) };
  const out = new Uint8ClampedArray(width * height * 4);
  if (w === 0 || h === 0 || width === 0 || height === 0) return { width, height, data: out };
  let opaque = true;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] !== 255) {
      opaque = false;
      break;
    }
  }
  if (opaque) {
    const f = resampleInterleaved(data, w, h, 4, width, height);
    for (let i = 0; i < out.length; i++) out[i] = f[i] + 0.5;
    return { width, height, data: out };
  }
  const pre = new Float32Array(w * h * 4);
  for (let i = 0; i < pre.length; i += 4) {
    const a = data[i + 3];
    pre[i] = data[i] * a;
    pre[i + 1] = data[i + 1] * a;
    pre[i + 2] = data[i + 2] * a;
    pre[i + 3] = a;
  }
  const f = resampleInterleaved(pre, w, h, 4, width, height);
  for (let i = 0; i < out.length; i += 4) {
    const a = f[i + 3];
    if (a > 1e-4) {
      const inv = 1 / a;
      out[i] = f[i] * inv + 0.5;
      out[i + 1] = f[i + 1] * inv + 0.5;
      out[i + 2] = f[i + 2] * inv + 0.5;
      out[i + 3] = a + 0.5;
    }
  }
  return { width, height, data: out };
}

export function resizeGray(src: GrayImage, width: number, height: number): GrayImage {
  checkSize(width, height);
  const { width: w, height: h, data } = src;
  if (width === w && height === h) return { width, height, data: new Uint8Array(data) };
  const out = new Uint8Array(width * height);
  if (w === 0 || h === 0 || width === 0 || height === 0) return { width, height, data: out };
  const f = resampleInterleaved(data, w, h, 1, width, height);
  for (let i = 0; i < out.length; i++) {
    const v = f[i] + 0.5;
    out[i] = v > 255 ? 255 : v;
  }
  return { width, height, data: out };
}

/** Bilinear (area-average when shrinking); NaN / non-finite samples are ignored (weights renormalised). */
export function resizeFloat(src: FloatImage, width: number, height: number): FloatImage {
  checkSize(width, height);
  const { width: w, height: h, data } = src;
  if (width === w && height === h) return { width, height, data: new Float32Array(data) };
  const out = new Float32Array(width * height);
  if (w === 0 || h === 0 || width === 0 || height === 0) return { width, height, data: out.fill(NaN) };
  // resample value*valid and valid together, then divide
  const pair = new Float32Array(w * h * 2);
  let allFinite = true;
  for (let i = 0; i < w * h; i++) {
    const v = data[i];
    if (Number.isFinite(v)) {
      pair[i * 2] = v;
      pair[i * 2 + 1] = 1;
    } else allFinite = false;
  }
  if (allFinite) {
    return { width, height, data: resampleInterleaved(data, w, h, 1, width, height) };
  }
  const f = resampleInterleaved(pair, w, h, 2, width, height);
  for (let i = 0; i < out.length; i++) {
    const wt = f[i * 2 + 1];
    out[i] = wt > 1e-6 ? f[i * 2] / wt : NaN;
  }
  return { width, height, data: out };
}

function normRect(rect: Rect): { x: number; y: number; w: number; h: number } {
  const x = Math.round(rect.x);
  const y = Math.round(rect.y);
  const w = Math.max(0, Math.round(rect.x + rect.width) - x);
  const h = Math.max(0, Math.round(rect.y + rect.height) - y);
  return { x, y, w, h };
}

/** Crops to `rect` (rounded to integers). Parts of the rect outside the image are transparent black. */
export function cropRgba(src: RgbaImage, rect: Rect): RgbaImage {
  const { x, y, w, h } = normRect(rect);
  const out = new Uint8ClampedArray(w * h * 4);
  const x0 = Math.max(0, x);
  const x1 = Math.min(src.width, x + w);
  const y0 = Math.max(0, y);
  const y1 = Math.min(src.height, y + h);
  if (x1 > x0) {
    for (let yy = y0; yy < y1; yy++) {
      const s = (yy * src.width + x0) * 4;
      out.set(src.data.subarray(s, s + (x1 - x0) * 4), ((yy - y) * w + (x0 - x)) * 4);
    }
  }
  return { width: w, height: h, data: out };
}

/** Crops to `rect`. Outside the image the result is 0. */
export function cropGray(src: GrayImage, rect: Rect): GrayImage {
  const { x, y, w, h } = normRect(rect);
  const out = new Uint8Array(w * h);
  const x0 = Math.max(0, x);
  const x1 = Math.min(src.width, x + w);
  const y0 = Math.max(0, y);
  const y1 = Math.min(src.height, y + h);
  if (x1 > x0) {
    for (let yy = y0; yy < y1; yy++) {
      const s = yy * src.width + x0;
      out.set(src.data.subarray(s, s + (x1 - x0)), (yy - y) * w + (x0 - x));
    }
  }
  return { width: w, height: h, data: out };
}

/** Crops to `rect`. Outside the image the result is NaN. */
export function cropFloat(src: FloatImage, rect: Rect): FloatImage {
  const { x, y, w, h } = normRect(rect);
  const out = new Float32Array(w * h).fill(NaN);
  const x0 = Math.max(0, x);
  const x1 = Math.min(src.width, x + w);
  const y0 = Math.max(0, y);
  const y1 = Math.min(src.height, y + h);
  if (x1 > x0) {
    for (let yy = y0; yy < y1; yy++) {
      const s = yy * src.width + x0;
      out.set(src.data.subarray(s, s + (x1 - x0)), (yy - y) * w + (x0 - x));
    }
  }
  return { width: w, height: h, data: out };
}
