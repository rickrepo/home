import type { RgbaImage } from '../core/types';
import { resizeRgba } from './resample';

/** Rec.601 luma of an RGBA buffer as Float32 (0..255). */
function lumaOf(img: RgbaImage): Float32Array {
  const n = img.width * img.height;
  const d = img.data;
  const out = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) out[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
  return out;
}

function fitWithin(img: RgbaImage, maxSide: number): RgbaImage {
  const m = Math.max(img.width, img.height);
  if (m <= maxSide) return img;
  const s = maxSide / m;
  return resizeRgba(img, Math.max(1, Math.round(img.width * s)), Math.max(1, Math.round(img.height * s)));
}

/**
 * Variance of the 4-neighbour Laplacian of luma, computed on a copy downscaled so its longest
 * side is <= 384 px (makes the score comparable between resolutions and cheap). Higher = sharper.
 */
export function sharpness(rgba: RgbaImage): number {
  if (rgba.width < 3 || rgba.height < 3) return 0;
  const small = fitWithin(rgba, 384);
  const { width: w, height: h } = small;
  if (w < 3 || h < 3) return 0;
  const L = lumaOf(small);
  let sum = 0;
  let sum2 = 0;
  for (let y = 1; y < h - 1; y++) {
    const o = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = o + x;
      const v = L[i - 1] + L[i + 1] + L[i - w] + L[i + w] - 4 * L[i];
      sum += v;
      sum2 += v * v;
    }
  }
  const cnt = (w - 2) * (h - 2);
  const mean = sum / cnt;
  return Math.max(0, sum2 / cnt - mean * mean);
}

/** Fraction (0..1) of pixels that are blown out (any channel-max >= 250) / crushed (luma <= 5). */
export function exposureClipping(rgba: RgbaImage): { over: number; under: number } {
  const n = rgba.width * rgba.height;
  if (n === 0) return { over: 0, under: 0 };
  const d = rgba.data;
  let over = 0;
  let under = 0;
  for (let j = 0; j < n * 4; j += 4) {
    const r = d[j];
    const g = d[j + 1];
    const b = d[j + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    if (y >= 250) over++;
    else if (y <= 5) under++;
  }
  return { over: over / n, under: under / n };
}

const SIG = 16;

/**
 * 16x16 area-averaged luma, mean removed and scaled to unit variance (so the signature is
 * insensitive to exposure / contrast changes). Flat images give an all-zero signature.
 */
export function frameSignature(rgba: RgbaImage): Float32Array {
  const sig = new Float32Array(SIG * SIG);
  if (rgba.width === 0 || rgba.height === 0) return sig;
  const L = lumaOf(resizeRgba(rgba, SIG, SIG));
  let mean = 0;
  for (let i = 0; i < L.length; i++) mean += L[i];
  mean /= L.length;
  let v = 0;
  for (let i = 0; i < L.length; i++) v += (L[i] - mean) * (L[i] - mean);
  const sd = Math.sqrt(v / L.length);
  if (sd < 0.5) return sig;
  for (let i = 0; i < L.length; i++) sig[i] = (L[i] - mean) / sd;
  return sig;
}

/** RMS difference between two signatures: 0 = identical, ~1.4 = unrelated, 2 = inverted. */
export function signatureDistance(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s / n);
}

/**
 * Chooses up to `count` frames that are sharp and mutually different.
 * Greedy: start with the sharpest frame, then repeatedly add the frame maximising
 * (relative sharpness) x (distance to the nearest already chosen frame). Frames that are
 * near-duplicates of a chosen one (distance < 0.12) are never added, so fewer than `count`
 * may be returned. Result is sorted by time.
 */
export function selectKeyframes(
  frames: { sharpness: number; signature: Float32Array; time: number }[],
  count: number,
): number[] {
  const n = frames.length;
  if (n === 0 || count <= 0) return [];
  let maxSharp = 0;
  for (const f of frames) if (f.sharpness > maxSharp) maxSharp = f.sharpness;
  const rel = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    // sqrt compresses the huge dynamic range of Laplacian variance
    rel[i] = maxSharp > 0 ? Math.sqrt(Math.max(0, frames[i].sharpness) / maxSharp) : 1;
  }
  let first = 0;
  for (let i = 1; i < n; i++) if (rel[i] > rel[first]) first = i;
  const chosen: number[] = [first];
  const minDist = new Float32Array(n).fill(Infinity);
  const used = new Uint8Array(n);
  used[first] = 1;
  const DUP = 0.12;
  while (chosen.length < count) {
    const lastSig = frames[chosen[chosen.length - 1]].signature;
    let best = -1;
    let bestScore = 0;
    for (let i = 0; i < n; i++) {
      if (used[i]) continue;
      const d = signatureDistance(frames[i].signature, lastSig);
      if (d < minDist[i]) minDist[i] = d;
      if (minDist[i] < DUP) continue;
      const score = (0.15 + rel[i]) * minDist[i];
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    if (best < 0) break;
    used[best] = 1;
    chosen.push(best);
  }
  chosen.sort((a, b) => frames[a].time - frames[b].time || a - b);
  return chosen;
}
