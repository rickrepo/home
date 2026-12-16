/**
 * Spatial chunking of a surfel cloud for culling and level of detail. Pure CPU, no DOM/GL.
 *
 * The cloud is first bucketed by dominant normal direction (6 buckets → walls/floor/ceiling end up in chunks
 * with tight normal cones, so whole chunks can be back-face culled), then split by a median kd-tree until a
 * chunk holds at most `maxChunk` surfels. Inside a chunk the surfels are stored in a STRATIFIED order
 * (bit-reversed Morton rank): any prefix of the chunk is a spatially uniform subsample, so LOD is simply
 * "draw the first k instances with radii scaled by sqrt(n/k)".
 *
 * Packed instance layout (16 bytes, little endian), chunk-relative so it survives 16-bit quantisation:
 *   u16 x,y,z   position = origin + q * scale.xyz         (≈ 15 µm steps for a 1 m chunk)
 *   u16 r       radius   = r * scale.w
 *   i8  nx,ny,nz, 0
 *   u8  r,g,b (sRGB), 255
 */
import type { SurfelCloud, Vec3 } from '../core/walk';

export const INSTANCE_BYTES = 16;

export interface Chunk {
  page: number;
  /** First instance within the page. */
  first: number;
  count: number;
  min: Vec3;
  max: Vec3;
  origin: Vec3;
  /** xyz: position step, w: radius step. */
  scale: [number, number, number, number];
  meanRadius: number;
  maxRadius: number;
  /** Normal cone: all normals n satisfy dot(n, coneAxis) >= coneCos. */
  coneAxis: Vec3;
  coneCos: number;
}

export interface ChunkSet {
  count: number;
  chunks: Chunk[];
  /** Packed instance data, a few MB each (kept for context restore and CPU picking). */
  pages: ArrayBuffer[];
  /** Robust bounds (0.5–99.5 percentile per axis). */
  bounds: { min: Vec3; max: Vec3 };
  medianRadius: number;
}

export interface BuildOptions {
  maxChunk?: number;
  /** Max instances per page (default 1<<19 = 8 MB). */
  pageInstances?: number;
  onProgress?: (p: number) => void;
  /** Called to hand control back to the event loop; when omitted the build is synchronous. */
  yieldFn?: () => Promise<void>;
  /** Time slice in ms between yields (default 10). */
  sliceMs?: number;
}

const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now());

function part1by2(x: number): number {
  x &= 0x3ff;
  x = (x | (x << 16)) & 0x30000ff;
  x = (x | (x << 8)) & 0x300f00f;
  x = (x | (x << 4)) & 0x30c30c3;
  x = (x | (x << 2)) & 0x9249249;
  return x;
}

/** Quickselect: rearranges idx[lo..hi) so that idx[k] holds the k-th smallest key and smaller keys precede it. */
function select(idx: Uint32Array, pos: Float32Array, axis: number, lo: number, hi: number, k: number): void {
  hi--;
  while (hi > lo) {
    const mid = (lo + hi) >>> 1;
    // median of three as pivot
    const a = pos[idx[lo] * 3 + axis], b = pos[idx[mid] * 3 + axis], c = pos[idx[hi] * 3 + axis];
    const pivot = a < b ? (b < c ? b : a < c ? c : a) : a < c ? a : b < c ? c : b;
    let i = lo, j = hi;
    while (i <= j) {
      while (pos[idx[i] * 3 + axis] < pivot) i++;
      while (pos[idx[j] * 3 + axis] > pivot) j--;
      if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return;
  }
}

function percentileBounds(pos: Float32Array, n: number): { min: Vec3; max: Vec3 } {
  const step = Math.max(1, Math.floor(n / 200000));
  const m = Math.ceil(n / step);
  const tmp = new Float32Array(m);
  const min: Vec3 = [0, 0, 0], max: Vec3 = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    let k = 0;
    for (let i = 0; i < n; i += step) tmp[k++] = pos[i * 3 + a];
    const s = tmp.subarray(0, k).sort();
    min[a] = s[Math.floor(0.005 * (k - 1))] ?? 0; max[a] = s[Math.ceil(0.995 * (k - 1))] ?? 0;
  }
  return { min, max };
}

export async function buildChunks(cloud: SurfelCloud, opts: BuildOptions = {}): Promise<ChunkSet> {
  const n = cloud.count;
  const pos = cloud.positions, nrm = cloud.normals, rad = cloud.radii, col = cloud.colors;
  const maxChunk = opts.maxChunk ?? Math.max(2048, Math.min(16384, Math.round(n / 300)));
  const pageInstances = Math.max(maxChunk, opts.pageInstances ?? 1 << 19);
  const slice = opts.sliceMs ?? 10;
  let last = now();
  const breathe = async (p: number): Promise<void> => {
    if (!opts.yieldFn) return;
    const t = now();
    if (t - last < slice) return;
    opts.onProgress?.(p);
    await opts.yieldFn();
    last = now();
  };

  // --- bucket by dominant normal axis (counting sort into idx) ---
  const idx = new Uint32Array(n);
  const bucketOf = new Uint8Array(n);
  const counts = new Uint32Array(7);
  for (let i = 0; i < n; i++) {
    const x = nrm[i * 3], y = nrm[i * 3 + 1], z = nrm[i * 3 + 2];
    const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
    const b = ay >= ax && ay >= az ? (y >= 0 ? 0 : 1) : ax >= az ? (x >= 0 ? 2 : 3) : z >= 0 ? 4 : 5;
    bucketOf[i] = b; counts[b + 1]++;
  }
  for (let b = 0; b < 6; b++) counts[b + 1] += counts[b];
  const stack: number[] = [];
  {
    const cursor = counts.slice(0, 6);
    for (let i = 0; i < n; i++) idx[cursor[bucketOf[i]]++] = i;
    for (let b = 5; b >= 0; b--) if (counts[b + 1] > counts[b]) stack.push(counts[b], counts[b + 1]);
  }
  await breathe(0.05);

  // --- kd split ---
  const leaves: number[] = [];
  let splitDone = 0;
  while (stack.length) {
    const hi = stack.pop()!, lo = stack.pop()!;
    const cnt = hi - lo;
    if (cnt <= maxChunk) { leaves.push(lo, hi); splitDone += cnt; continue; }
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = lo; i < hi; i++) {
      const j = idx[i] * 3; const x = pos[j], y = pos[j + 1], z = pos[j + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0;
    const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
    const mid = (lo + hi) >>> 1;
    select(idx, pos, axis, lo, hi, mid);
    stack.push(mid, hi, lo, mid);
    await breathe(0.05 + 0.35 * (splitDone / n));
  }

  // --- pack leaves ---
  const chunks: Chunk[] = [];
  const pages: ArrayBuffer[] = [];
  let pageBuf: ArrayBuffer | null = null, pageU16!: Uint16Array, pageI8!: Int8Array, pageU8!: Uint8Array, pageFill = 0, pageCap = 0;
  let remaining = n, packed = 0, radiusSum = 0;
  const keys = new Float64Array(maxChunk);
  for (let l = 0; l < leaves.length; l += 2) {
    const lo = leaves[l], hi = leaves[l + 1], cnt = hi - lo;
    if (!pageBuf || pageFill + cnt > pageCap) {
      pageCap = Math.max(cnt, Math.min(pageInstances, remaining));
      pageBuf = new ArrayBuffer(pageCap * INSTANCE_BYTES);
      pageU16 = new Uint16Array(pageBuf); pageI8 = new Int8Array(pageBuf); pageU8 = new Uint8Array(pageBuf);
      pages.push(pageBuf); pageFill = 0;
    }
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let sx = 0, sy = 0, sz = 0, rs = 0, rmax = 0;
    for (let i = lo; i < hi; i++) {
      const s = idx[i], j = s * 3; const x = pos[j], y = pos[j + 1], z = pos[j + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
      sx += nrm[j]; sy += nrm[j + 1]; sz += nrm[j + 2];
      const r = rad[s]; rs += r; if (r > rmax) rmax = r;
    }
    const ex = Math.max(x1 - x0, 1e-6), ey = Math.max(y1 - y0, 1e-6), ez = Math.max(z1 - z0, 1e-6);
    let al = Math.hypot(sx, sy, sz);
    if (al < 1e-6) { sx = 0; sy = 1; sz = 0; al = 1; }
    const axn: Vec3 = [sx / al, sy / al, sz / al];
    let coneCos = 1;
    // stratified order: sort by Morton code, emit in bit-reversed rank order
    const mx = 1023 / ex, my = 1023 / ey, mz = 1023 / ez;
    for (let i = 0; i < cnt; i++) {
      const j = idx[lo + i] * 3;
      const m = part1by2(((pos[j] - x0) * mx) | 0) | (part1by2(((pos[j + 1] - y0) * my) | 0) << 1) | (part1by2(((pos[j + 2] - z0) * mz) | 0) << 2);
      keys[i] = m * 65536 + i;
    }
    const sorted = keys.subarray(0, cnt).sort();
    let bits = 0; while (1 << bits < cnt) bits++;
    const qx = 65535 / ex, qy = 65535 / ey, qz = 65535 / ez, qr = rmax > 0 ? 65535 / rmax : 0;
    let o = pageFill;
    for (let i = 0, lim = 1 << bits; i < lim; i++) {
      let rev = 0;
      for (let b = 0, v = i; b < bits; b++, v >>= 1) rev = (rev << 1) | (v & 1);
      if (rev >= cnt) continue;
      const s = idx[lo + (sorted[rev] % 65536)], j = s * 3;
      const w = o * 8, bo = o * 16;
      pageU16[w] = Math.round((pos[j] - x0) * qx); pageU16[w + 1] = Math.round((pos[j + 1] - y0) * qy); pageU16[w + 2] = Math.round((pos[j + 2] - z0) * qz);
      pageU16[w + 3] = Math.max(1, Math.round(rad[s] * qr));
      const nx = nrm[j], ny = nrm[j + 1], nz = nrm[j + 2];
      pageI8[bo + 8] = nx; pageI8[bo + 9] = ny; pageI8[bo + 10] = nz; pageI8[bo + 11] = 0;
      pageU8[bo + 12] = col[j]; pageU8[bo + 13] = col[j + 1]; pageU8[bo + 14] = col[j + 2]; pageU8[bo + 15] = 255;
      const nl = Math.hypot(nx, ny, nz) || 1;
      const d = (nx * axn[0] + ny * axn[1] + nz * axn[2]) / nl;
      if (d < coneCos) coneCos = d;
      o++;
    }
    chunks.push({
      page: pages.length - 1, first: pageFill, count: cnt,
      min: [x0, y0, z0], max: [x1, y1, z1], origin: [x0, y0, z0],
      scale: [ex / 65535, ey / 65535, ez / 65535, rmax / 65535],
      meanRadius: rs / cnt, maxRadius: rmax, coneAxis: axn, coneCos,
    });
    radiusSum += rs;
    pageFill += cnt; remaining -= cnt; packed += cnt;
    await breathe(0.4 + 0.6 * (packed / n));
  }
  // median radius from a sample
  const step = Math.max(1, Math.floor(n / 50000));
  const rsamp: number[] = [];
  for (let i = 0; i < n; i += step) rsamp.push(rad[i]);
  rsamp.sort((a, b) => a - b);
  opts.onProgress?.(1);
  return {
    count: n, chunks, pages,
    bounds: n ? percentileBounds(pos, n) : { min: [0, 0, 0], max: [0, 0, 0] },
    medianRadius: rsamp.length ? rsamp[rsamp.length >> 1] : radiusSum / Math.max(1, n),
  };
}

/** Decodes instance `i` of a chunk (for picking / tests). */
export function decodeInstance(set: ChunkSet, c: Chunk, i: number): { position: Vec3; normal: Vec3; radius: number; color: Vec3 } {
  const u16 = new Uint16Array(set.pages[c.page]), i8 = new Int8Array(set.pages[c.page]), u8 = new Uint8Array(set.pages[c.page]);
  const w = (c.first + i) * 8, b = (c.first + i) * 16;
  const nl = Math.hypot(i8[b + 8], i8[b + 9], i8[b + 10]) || 1;
  return {
    position: [c.origin[0] + u16[w] * c.scale[0], c.origin[1] + u16[w + 1] * c.scale[1], c.origin[2] + u16[w + 2] * c.scale[2]],
    radius: u16[w + 3] * c.scale[3],
    normal: [i8[b + 8] / nl, i8[b + 9] / nl, i8[b + 10] / nl],
    color: [u8[b + 12], u8[b + 13], u8[b + 14]],
  };
}
