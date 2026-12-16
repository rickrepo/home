import type { FloatImage } from '../core/types';

export type DepthSampleMode = 'bilinear' | 'min-neighbour';

/**
 * Bilinear sample of a depth map (any resolution) at full-image pixel coords (u,v), given
 * the full image size. Pixel centres are at +0.5. Non-finite / non-positive neighbours are
 * ignored (weights renormalised); returns NaN if all four are invalid.
 *
 * mode 'min-neighbour' (edge aware): when the four neighbours disagree by more than 6 %
 * (a silhouette), the nearest (smallest) depth is returned instead of a fg/bg mixture.
 */
export function sampleDepth(
  depth: FloatImage,
  u: number,
  v: number,
  imageWidth: number,
  imageHeight: number,
  mode: DepthSampleMode = 'bilinear',
): number {
  const w = depth.width;
  const h = depth.height;
  let x = (u * w) / imageWidth - 0.5;
  let y = (v * h) / imageHeight - 0.5;
  if (x < 0) x = 0;
  else if (x > w - 1) x = w - 1;
  if (y < 0) y = 0;
  else if (y > h - 1) y = h - 1;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = x - x0;
  const fy = y - y0;
  const d = depth.data;
  const v00 = d[y0 * w + x0];
  const v10 = d[y0 * w + x1];
  const v01 = d[y1 * w + x0];
  const v11 = d[y1 * w + x1];
  let sw = 0;
  let sv = 0;
  let mn = Infinity;
  let mx = -Infinity;
  const acc = (val: number, wt: number) => {
    if (val > 0 && isFinite(val)) {
      sw += wt;
      sv += wt * val;
      if (val < mn) mn = val;
      if (val > mx) mx = val;
    }
  };
  acc(v00, (1 - fx) * (1 - fy));
  acc(v10, fx * (1 - fy));
  acc(v01, (1 - fx) * fy);
  acc(v11, fx * fy);
  if (mn === Infinity) return NaN;
  if (mode === 'min-neighbour' && mx > mn * 1.06) return mn;
  if (sw <= 1e-9) return mn;
  return sv / sw;
}

/** Plain bilinear sample of any float image at full-image pixel coords (no validity logic). */
export function sampleBilinear(img: FloatImage, u: number, v: number, imageWidth: number, imageHeight: number): number {
  const w = img.width;
  const h = img.height;
  let x = (u * w) / imageWidth - 0.5;
  let y = (v * h) / imageHeight - 0.5;
  if (x < 0) x = 0;
  else if (x > w - 1) x = w - 1;
  if (y < 0) y = 0;
  else if (y > h - 1) y = h - 1;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = x - x0;
  const fy = y - y0;
  const d = img.data;
  return (
    (d[y0 * w + x0] * (1 - fx) + d[y0 * w + x1] * fx) * (1 - fy) + (d[y1 * w + x0] * (1 - fx) + d[y1 * w + x1] * fx) * fy
  );
}

/** Deterministic PRNG (mulberry32). */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** q-quantile (0..1) of the values (copies + sorts). */
export function quantile(values: ArrayLike<number>, q: number): number {
  const n = values.length;
  if (n === 0) return NaN;
  const a = Float64Array.from(values as ArrayLike<number>);
  a.sort();
  const p = Math.min(n - 1, Math.max(0, q * (n - 1)));
  const i = Math.floor(p);
  const f = p - i;
  return i + 1 < n ? a[i] * (1 - f) + a[i + 1] * f : a[i];
}
/** Quantile on an already sorted array. */
export function sortedQuantile(a: ArrayLike<number>, q: number): number {
  const n = a.length;
  if (n === 0) return NaN;
  const p = Math.min(n - 1, Math.max(0, q * (n - 1)));
  const i = Math.floor(p);
  const f = p - i;
  return i + 1 < n ? a[i] * (1 - f) + a[i + 1] * f : a[i];
}
