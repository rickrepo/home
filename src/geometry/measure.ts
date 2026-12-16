/**
 * Measuring in a calibrated photo: point-to-point distances and object size / pose.
 */
import type { DepthCalibration, FloatImage, GrayImage, Intrinsics, Rect, Vec3 } from '../core/types';
import { camToWorld, floorDepthAt, unproject } from './camera';
import { sampleDepth, sortedQuantile } from './sampling';

/**
 * Metric distance between two image points using the metric depth map (full-image pixel
 * coords; `k` are the intrinsics of the full image, depth may be any resolution).
 * Uses edge-aware sampling so a point clicked on a silhouette takes the nearer surface.
 */
export function measureDistance(p0: [number, number], p1: [number, number], depth: FloatImage, k: Intrinsics): number {
  const z0 = sampleDepth(depth, p0[0], p0[1], k.width, k.height, 'min-neighbour');
  const z1 = sampleDepth(depth, p1[0], p1[1], k.width, k.height, 'min-neighbour');
  const a = unproject(p0[0], p0[1], z0, k);
  const b = unproject(p1[0], p1[1], z1, k);
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export interface ObjectEstimate {
  /** width: horizontal extent perpendicular to the viewing direction; height: extent along world up; depth: visible front-back extent. */
  size: { width: number; height: number; depth: number };
  /**
   * World point of the ground-contact centre: laterally the middle of the object, along the
   * viewing direction the front face pushed back by depth/2; y = 0 when floor-standing,
   * otherwise the height of the object's underside.
   */
  position: Vec3;
  /** Image row, in rect coordinates (0..rect.height), where the object meets the floor. Can exceed rect.height for objects that do not touch the floor (row of the floor point beneath them). */
  groundRow: number;
  /** z-depth (m) of the object's front surface (median of the nearest third of its pixels). */
  distance: number;
  floorStanding: boolean;
  /** Always true: from one view only the visible front-back extent can be measured. */
  depthIsLowerBound: boolean;
  /** Number of mask pixels (at mask resolution) that contributed. 0 = nothing measurable (sizes are 0). */
  samples: number;
}

/**
 * Size & pose of a segmented object. `mask` covers `rect` of the full image (mask size may
 * differ from rect size: it is resampled), `depth` is the scene metric depth map (any
 * resolution, covering the full image described by `k`).
 *
 * Robust to depth bleeding at the silhouette: depths are taken from the eroded mask interior
 * and propagated outwards to the mask edge, so the full silhouette is measured with interior depth;
 * extents use 0.5–99.5 percentiles.
 */
export function estimateObject(mask: GrayImage, rect: Rect, depth: FloatImage, k: Intrinsics, calib: DepthCalibration): ObjectEstimate {
  const mw = mask.width;
  const mh = mask.height;
  const md = mask.data;
  const n = mw * mh;
  const empty: ObjectEstimate = {
    size: { width: 0, height: 0, depth: 0 },
    position: [0, 0, 0],
    groundRow: rect.height,
    distance: NaN,
    floorStanding: false,
    depthIsLowerBound: true,
    samples: 0,
  };
  if (n === 0) return empty;
  const sx = rect.width / mw;
  const sy = rect.height / mh;

  // --- erosion distance (chamfer, 4-neighbour) inside the mask -------------------------------
  const inside = new Uint8Array(n);
  let count = 0;
  let minX = mw, maxX = -1, minY = mh, maxY = -1;
  for (let i = 0; i < n; i++)
    if (md[i] > 127) {
      inside[i] = 1;
      count++;
      const x = i % mw;
      const y = (i / mw) | 0;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  if (count < 4) return empty;
  const dist = new Uint16Array(n);
  const BIG = 60000;
  for (let y = 0; y < mh; y++)
    for (let x = 0; x < mw; x++) {
      const i = y * mw + x;
      if (!inside[i]) continue;
      // image border does not count as an edge only if the rect itself is clipped by the image: treat as edge anyway
      const l = x > 0 ? dist[i - 1] : 0;
      const t = y > 0 ? dist[i - mw] : 0;
      dist[i] = Math.min(BIG, Math.min(l, t) + 1);
    }
  for (let y = mh - 1; y >= 0; y--)
    for (let x = mw - 1; x >= 0; x--) {
      const i = y * mw + x;
      if (!inside[i]) continue;
      const r = x < mw - 1 ? dist[i + 1] : 0;
      const b = y < mh - 1 ? dist[i + mw] : 0;
      const m = Math.min(r, b) + 1;
      if (m < dist[i]) dist[i] = m;
    }
  // erosion radius: ~2 px of the depth map, expressed in mask pixels, but never more than a
  // quarter of the object's thickness.
  const depthPxPerMaskPx = Math.max((sx * depth.width) / k.width, (sy * depth.height) / k.height);
  let maxDist = 0;
  for (let i = 0; i < n; i++) if (dist[i] > maxDist) maxDist = dist[i];
  let radius = Math.max(1, Math.round(2 / Math.max(depthPxPerMaskPx, 1e-6)));
  radius = Math.max(1, Math.min(radius, Math.floor(maxDist / 2)));

  // --- interior depth, then propagate to the rim --------------------------------------------
  const z = new Float32Array(n);
  const interiorZ: number[] = [];
  for (let y = minY; y <= maxY; y++)
    for (let x = minX; x <= maxX; x++) {
      const i = y * mw + x;
      if (!inside[i] || dist[i] <= radius) continue;
      const u = rect.x + (x + 0.5) * sx;
      const v = rect.y + (y + 0.5) * sy;
      const zz = sampleDepth(depth, u, v, k.width, k.height);
      if (zz > 0 && isFinite(zz)) {
        z[i] = zz;
        interiorZ.push(zz);
      }
    }
  if (interiorZ.length < 4) {
    // tiny / thin object: fall back to all mask pixels with nearest-surface sampling
    interiorZ.length = 0;
    for (let i = 0; i < n; i++) {
      if (!inside[i]) continue;
      const u = rect.x + ((i % mw) + 0.5) * sx;
      const v = rect.y + (((i / mw) | 0) + 0.5) * sy;
      const zz = sampleDepth(depth, u, v, k.width, k.height, 'min-neighbour');
      if (zz > 0 && isFinite(zz)) {
        z[i] = zz;
        interiorZ.push(zz);
      }
    }
    if (interiorZ.length < 1) return empty;
  }
  interiorZ.sort((a, b) => a - b);
  // clamp interior outliers (holes in the mask seeing the background) to Tukey-style fences;
  // plain percentiles would clip the far corner of an obliquely seen object
  const z05 = sortedQuantile(interiorZ, 0.05);
  const z95 = sortedQuantile(interiorZ, 0.95);
  const zLo = z05 - 0.5 * (z95 - z05) - 0.02;
  const zHi = z95 + 0.5 * (z95 - z05) + 0.02;
  for (let i = 0; i < n; i++) if (z[i] > 0) z[i] = z[i] < zLo ? zLo : z[i] > zHi ? zHi : z[i];
  // onion-peel outwards: rim pixels are extrapolated linearly in INVERSE depth (exact for planes)
  // from the two known pixels behind them in each 4-direction; falls back to the neighbour value.
  const offs = [-1, 1, -mw, mw];
  for (let pass = 0; pass < radius + 2; pass++) {
    const add: number[] = [];
    for (let y = minY; y <= maxY; y++)
      for (let x = minX; x <= maxX; x++) {
        const i = y * mw + x;
        if (!inside[i] || z[i] > 0) continue;
        let s = 0, c = 0;
        for (let o = 0; o < 4; o++) {
          if ((o === 0 && x < 1) || (o === 1 && x > mw - 2) || (o === 2 && y < 1) || (o === 3 && y > mh - 2)) continue;
          const z1 = z[i + offs[o]];
          if (!(z1 > 0)) continue;
          let inv = 1 / z1;
          const two = (o === 0 && x >= 2) || (o === 1 && x <= mw - 3) || (o === 2 && y >= 2) || (o === 3 && y <= mh - 3);
          if (two) {
            const z2 = z[i + 2 * offs[o]];
            if (z2 > 0) inv = 2 / z1 - 1 / z2;
          }
          let zz = inv > 0 ? 1 / inv : zHi;
          zz = zz < zLo ? zLo : zz > zHi ? zHi : zz;
          s += zz;
          c++;
        }
        if (c) add.push(i, s / c);
      }
    if (!add.length) break;
    for (let j = 0; j < add.length; j += 2) z[add[j]] = add[j + 1];
  }

  // --- world points --------------------------------------------------------------------------
  const m = count;
  const wx = new Float32Array(m);
  const wy = new Float32Array(m);
  const wz = new Float32Array(m);
  const zs = new Float32Array(m);
  let c = 0;
  let cxw = 0, czw = 0;
  for (let y = minY; y <= maxY; y++)
    for (let x = minX; x <= maxX; x++) {
      const i = y * mw + x;
      if (!inside[i] || !(z[i] > 0)) continue;
      const u = rect.x + (x + 0.5) * sx;
      const v = rect.y + (y + 0.5) * sy;
      const p = camToWorld(unproject(u, v, z[i], k), calib);
      wx[c] = p[0];
      wy[c] = p[1];
      wz[c] = p[2];
      zs[c] = z[i];
      cxw += p[0];
      czw += p[2];
      c++;
    }
  if (c < 1) return empty;
  cxw /= c;
  czw /= c;
  // horizontal viewing direction f (camera is above the world origin) and lateral axis l
  let fn = Math.hypot(cxw, czw);
  let fxw = 0, fzw = -1;
  if (fn > 1e-6) {
    fxw = cxw / fn;
    fzw = czw / fn;
  }
  const lxw = -fzw; // l = f rotated so that it points to image right ( x right when f = -Z )
  const lzw = fxw;
  const lat = new Float32Array(c);
  const fwd = new Float32Array(c);
  for (let i = 0; i < c; i++) {
    lat[i] = wx[i] * lxw + wz[i] * lzw;
    fwd[i] = wx[i] * fxw + wz[i] * fzw;
  }
  const sLat = lat.slice().sort();
  const sFwd = fwd.slice().sort();
  const sY = wy.subarray(0, c).slice().sort();
  const sZ = zs.subarray(0, c).slice().sort();
  const latLo = sortedQuantile(sLat, 0.005);
  const latHi = sortedQuantile(sLat, 0.995);
  const fwdLo = sortedQuantile(sFwd, 0.005);
  const fwdHi = sortedQuantile(sFwd, 0.995);
  const yLo = sortedQuantile(sY, 0.005);
  const yHi = sortedQuantile(sY, 0.995);

  const floorStanding = yLo < 0.08;
  const width = Math.max(0, latHi - latLo);
  const height = Math.max(0, floorStanding ? yHi : yHi - yLo);
  const objDepth = Math.max(0, fwdHi - fwdLo);
  const latC = (latLo + latHi) / 2;
  const fwdC = fwdLo + objDepth / 2;
  const position: Vec3 = [latC * lxw + fwdC * fxw, floorStanding ? 0 : yLo, latC * lzw + fwdC * fzw];

  // ground row: lowest mask row for floor-standing objects, else the row of the floor point under the object
  let groundRow = (maxY + 1) * sy;
  if (!floorStanding) {
    // march down the centre column from the object's bottom until the floor ray is as far as the object
    const zObj = sortedQuantile(sZ, 0.5);
    const uC = rect.x + ((minX + maxX + 1) / 2) * sx;
    let v = rect.y + (maxY + 1) * sy;
    const vEnd = v + 4 * k.height;
    const stepV = Math.max(1, k.height / 400);
    let found = false;
    for (; v < vEnd; v += stepV) {
      if (floorDepthAt(uC, v, k, calib) <= zObj) {
        found = true;
        break;
      }
    }
    if (found) groundRow = v - rect.y;
  }
  return {
    size: { width, height, depth: objDepth },
    position,
    groundRow,
    distance: sortedQuantile(sZ, 1 / 6),
    floorStanding,
    depthIsLowerBound: true,
    samples: c,
  };
}
