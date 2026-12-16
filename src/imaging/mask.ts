import type { GrayImage, Rect } from '../core/types';
import { boxBlur, edtSq } from './util';

function binarize(mask: GrayImage, invert = false): Uint8Array {
  const n = mask.width * mask.height;
  const out = new Uint8Array(n);
  const d = mask.data;
  if (invert) for (let i = 0; i < n; i++) out[i] = d[i] >= 128 ? 0 : 1;
  else for (let i = 0; i < n; i++) out[i] = d[i] >= 128 ? 1 : 0;
  return out;
}

/**
 * Morphological dilation with a disc of `radius` px (exact Euclidean, O(n) regardless of radius).
 * The mask is thresholded at 128; the result is binary 0/255. radius may be fractional.
 */
export function dilate(mask: GrayImage, radius: number): GrayImage {
  const { width, height } = mask;
  const n = width * height;
  const out = new Uint8Array(n);
  if (n === 0) return { width, height, data: out };
  if (!(radius > 0)) {
    for (let i = 0; i < n; i++) out[i] = mask.data[i] >= 128 ? 255 : 0;
    return { width, height, data: out };
  }
  const d = edtSq(binarize(mask), width, height);
  const r2 = radius * radius + 1e-6;
  for (let i = 0; i < n; i++) out[i] = d[i] <= r2 ? 255 : 0;
  return { width, height, data: out };
}

/**
 * Morphological erosion with a disc of `radius` px. Pixels outside the image count as "on"
 * (a mask touching the border is not eaten from the border side). Result is binary 0/255.
 */
export function erode(mask: GrayImage, radius: number): GrayImage {
  const { width, height } = mask;
  const n = width * height;
  const out = new Uint8Array(n);
  if (n === 0) return { width, height, data: out };
  if (!(radius > 0)) {
    for (let i = 0; i < n; i++) out[i] = mask.data[i] >= 128 ? 255 : 0;
    return { width, height, data: out };
  }
  const d = edtSq(binarize(mask, true), width, height);
  const r2 = radius * radius + 1e-6;
  for (let i = 0; i < n; i++) out[i] = d[i] > r2 ? 255 : 0;
  return { width, height, data: out };
}

/**
 * Approximate gaussian blur: three box blurs whose radii sum to `radius` (so the kernel support
 * is exactly ±radius px, sigma ≈ radius/2). Borders are handled by renormalising (no darkening).
 */
export function blurGray(mask: GrayImage, radius: number): GrayImage {
  const { width, height } = mask;
  const n = width * height;
  const out = new Uint8Array(n);
  const r = Math.max(0, Math.round(radius));
  if (r === 0 || n === 0) {
    out.set(mask.data);
    return { width, height, data: out };
  }
  const f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = mask.data[i];
  const tmp = new Float32Array(n);
  const radii = [Math.ceil(r / 3), Math.round(r / 3), Math.floor(r / 3)];
  // make the three radii sum to r
  radii[1] = r - radii[0] - radii[2];
  for (const rr of radii) if (rr > 0) boxBlur(f, width, height, rr, f, tmp);
  for (let i = 0; i < n; i++) out[i] = f[i] + 0.5;
  return { width, height, data: out };
}

/**
 * Labels 8-connected components of `on` (non-zero). Returns labels (0 = background, 1..count) and areas
 * (areas[label]).
 */
export function labelComponents(
  on: Uint8Array,
  w: number,
  h: number,
  eight = true,
): { labels: Int32Array; areas: number[]; count: number } {
  const n = w * h;
  const labels = new Int32Array(n);
  const areas: number[] = [0];
  const stack = new Int32Array(n);
  let count = 0;
  for (let s = 0; s < n; s++) {
    if (!on[s] || labels[s]) continue;
    count++;
    let sp = 0;
    stack[sp++] = s;
    labels[s] = count;
    let area = 0;
    while (sp > 0) {
      const i = stack[--sp];
      area++;
      const x = i % w;
      const y = (i - x) / w;
      const xl = x > 0;
      const xr = x < w - 1;
      if (xl && on[i - 1] && !labels[i - 1]) {
        labels[i - 1] = count;
        stack[sp++] = i - 1;
      }
      if (xr && on[i + 1] && !labels[i + 1]) {
        labels[i + 1] = count;
        stack[sp++] = i + 1;
      }
      if (y > 0) {
        const u = i - w;
        if (on[u] && !labels[u]) {
          labels[u] = count;
          stack[sp++] = u;
        }
        if (eight) {
          if (xl && on[u - 1] && !labels[u - 1]) {
            labels[u - 1] = count;
            stack[sp++] = u - 1;
          }
          if (xr && on[u + 1] && !labels[u + 1]) {
            labels[u + 1] = count;
            stack[sp++] = u + 1;
          }
        }
      }
      if (y < h - 1) {
        const d = i + w;
        if (on[d] && !labels[d]) {
          labels[d] = count;
          stack[sp++] = d;
        }
        if (eight) {
          if (xl && on[d - 1] && !labels[d - 1]) {
            labels[d - 1] = count;
            stack[sp++] = d - 1;
          }
          if (xr && on[d + 1] && !labels[d + 1]) {
            labels[d + 1] = count;
            stack[sp++] = d + 1;
          }
        }
      }
    }
    areas.push(area);
  }
  return { labels, areas, count };
}

/**
 * Keeps the largest 8-connected component of the mask (>=128). With `keepWithin` (0..1) also keeps
 * every other component whose area is >= keepWithin * largest area. Kept pixels retain their
 * original (possibly soft) value; everything else becomes 0.
 */
export function largestComponent(mask: GrayImage, opts?: { keepWithin?: number }): GrayImage {
  const { width, height } = mask;
  const n = width * height;
  const out = new Uint8Array(n);
  if (n === 0) return { width, height, data: out };
  const { labels, areas, count } = labelComponents(binarize(mask), width, height);
  if (count === 0) return { width, height, data: out };
  let best = 1;
  for (let l = 2; l <= count; l++) if (areas[l] > areas[best]) best = l;
  const kw = opts?.keepWithin;
  const minArea = kw !== undefined && kw > 0 ? kw * areas[best] : Infinity;
  const keep = new Uint8Array(count + 1);
  for (let l = 1; l <= count; l++) keep[l] = l === best || areas[l] >= minArea ? 1 : 0;
  for (let i = 0; i < n; i++) if (keep[labels[i]]) out[i] = mask.data[i];
  return { width, height, data: out };
}

/**
 * Fills holes: background regions (<128, 4-connected) that do not touch the image border and whose
 * area is <= maxHoleArea (default: unlimited) are set to 255. Other pixels keep their value.
 */
export function fillHoles(mask: GrayImage, maxHoleArea = Infinity): GrayImage {
  const { width: w, height: h } = mask;
  const n = w * h;
  const out = new Uint8Array(mask.data);
  if (n === 0) return { width: w, height: h, data: out };
  const { labels, areas, count } = labelComponents(binarize(mask, true), w, h, false);
  if (count === 0) return { width: w, height: h, data: out };
  const border = new Uint8Array(count + 1);
  for (let x = 0; x < w; x++) {
    border[labels[x]] = 1;
    border[labels[(h - 1) * w + x]] = 1;
  }
  for (let y = 0; y < h; y++) {
    border[labels[y * w]] = 1;
    border[labels[y * w + w - 1]] = 1;
  }
  for (let i = 0; i < n; i++) {
    const l = labels[i];
    if (l && !border[l] && areas[l] <= maxHoleArea) out[i] = 255;
  }
  return { width: w, height: h, data: out };
}

/** Tight bounding box of pixels >= threshold (default 128), or null when there are none. */
export function maskBounds(mask: GrayImage, threshold = 128): Rect | null {
  const { width: w, height: h, data } = mask;
  let x0 = w;
  let y0 = -1;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let first = -1;
    let last = -1;
    for (let x = 0; x < w; x++) {
      if (data[o + x] >= threshold) {
        if (first < 0) first = x;
        last = x;
      }
    }
    if (first >= 0) {
      if (y0 < 0) y0 = y;
      y1 = y;
      if (first < x0) x0 = first;
      if (last > x1) x1 = last;
    }
  }
  if (y0 < 0) return null;
  return { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
}

/** Number of pixels >= threshold (default 128). */
export function maskArea(mask: GrayImage, threshold = 128): number {
  const d = mask.data;
  let c = 0;
  for (let i = 0; i < d.length; i++) if (d[i] >= threshold) c++;
  return c;
}
