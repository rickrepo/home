/**
 * Raw monocular network output → metric z-depth, per the DepthFit contract in core/walk.ts.
 *
 *   z = 1 / (a·raw + b)  ×  bilinear(grid)
 *
 * GRID CONVENTION (the contract only says "bilinear over the image"): the gw×gh values are CELL CENTRED, like
 * pixels of a tiny image stretched over the frame — node (i, j) sits at normalised image position
 * ((i + 0.5)/gw, (j + 0.5)/gh); outside the outermost nodes the value is held constant (clamped).
 *
 * Missing depth: raw ≤ 0 or non-finite, or a·raw + b ≤ 0, yields z = 0 ("no measurement"; the fuser skips it).
 * For raw.kind === 'metric' the mapping is z = a·raw (b unused), as in core/types.ts.
 */
import type { DepthFit, FloatImage, RawDepth } from '../core/walk';

/** Farthest depth we believe from a monocular network (m); beyond this the pixel is treated as missing. */
export const MAX_FIT_DEPTH = 30;

/** Value of the correction grid at normalised image position (nx, ny) ∈ [0,1]². */
export function sampleFitGrid(grid: NonNullable<DepthFit['grid']>, nx: number, ny: number): number {
  const { gw, gh, data } = grid;
  let gx = nx * gw - 0.5, gy = ny * gh - 0.5;
  if (gx < 0) gx = 0; else if (gx > gw - 1) gx = gw - 1;
  if (gy < 0) gy = 0; else if (gy > gh - 1) gy = gh - 1;
  const x0 = Math.min(gw - 2 < 0 ? 0 : gw - 2, Math.floor(gx)), y0 = Math.min(gh - 2 < 0 ? 0 : gh - 2, Math.floor(gy));
  const x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
  const ax = gx - x0, ay = gy - y0;
  const a = data[y0 * gw + x0], b = data[y0 * gw + x1], c = data[y1 * gw + x0], d = data[y1 * gw + x1];
  return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay;
}

export function applyDepthFit(raw: RawDepth, fit: DepthFit): FloatImage {
  const { width: w, height: h, data } = raw;
  const out = new Float32Array(w * h);
  const { a, b } = fit;
  const metric = raw.kind === 'metric';
  const grid = fit.grid && fit.grid.gw > 0 && fit.grid.gh > 0 && fit.grid.data.length >= fit.grid.gw * fit.grid.gh ? fit.grid : null;
  // the grid is separable-bilinear: precompute the column taps once
  let cx0: Int32Array | null = null, cx1: Int32Array | null = null, cax: Float32Array | null = null;
  if (grid) {
    cx0 = new Int32Array(w); cx1 = new Int32Array(w); cax = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      let gx = ((x + 0.5) / w) * grid.gw - 0.5;
      if (gx < 0) gx = 0; else if (gx > grid.gw - 1) gx = grid.gw - 1;
      const x0 = Math.min(Math.max(0, grid.gw - 2), Math.floor(gx));
      cx0[x] = x0; cx1[x] = Math.min(grid.gw - 1, x0 + 1); cax[x] = gx - x0;
    }
  }
  for (let y = 0; y < h; y++) {
    let y0 = 0, y1 = 0, ay = 0;
    if (grid) {
      let gy = ((y + 0.5) / h) * grid.gh - 0.5;
      if (gy < 0) gy = 0; else if (gy > grid.gh - 1) gy = grid.gh - 1;
      y0 = Math.min(Math.max(0, grid.gh - 2), Math.floor(gy)); y1 = Math.min(grid.gh - 1, y0 + 1); ay = gy - y0;
    }
    for (let x = 0, i = y * w; x < w; x++, i++) {
      const r = data[i];
      if (!(r > 0) || r === Infinity) continue;
      let z: number;
      if (metric) z = a * r;
      else {
        const inv = a * r + b;
        if (!(inv > 0)) continue;
        z = 1 / inv;
      }
      if (grid) {
        const g = grid.data, gw = grid.gw;
        const xa = (cx0 as Int32Array)[x], xb = (cx1 as Int32Array)[x], ax = (cax as Float32Array)[x];
        z *= (g[y0 * gw + xa] * (1 - ax) + g[y0 * gw + xb] * ax) * (1 - ay) + (g[y1 * gw + xa] * (1 - ax) + g[y1 * gw + xb] * ax) * ay;
      }
      if (z > 0 && z < MAX_FIT_DEPTH) out[i] = z;
    }
  }
  return { width: w, height: h, data: out };
}
