/**
 * Sparse truncated-signed-distance volume: 8³ voxel blocks in an open-addressing hash, allocated on demand
 * around observed surfaces. Voxel node (i, j, k) sits at world position (i, j, k)·voxel.
 *
 * Sign convention: tsdf > 0 in free space (between camera and surface), < 0 behind the surface; values are
 * normalised by the truncation distance to [-1, 1].
 */

export const BS = 8;
export const BS3 = BS * BS * BS;
const KEY_OFF = 512; // blocks per axis: [-512, 511]

export interface DepthCam {
  /** Row-major camera-to-world rotation and camera centre. */
  R: ArrayLike<number>;
  t: ArrayLike<number>;
  fx: number; fy: number; cx: number; cy: number;
  w: number; h: number;
}

/** Indexed triangle soup straight out of the volume (before cleaning). */
export interface RawMesh {
  positions: Float32Array;
  indices: Uint32Array;
  /** Per vertex: smallest fusion weight of the voxels it was interpolated from (≈0 for hole-filled surface). */
  conf: Float32Array;
  vertexCount: number;
  triCount: number;
}

/** Weight given to voxels invented by hole filling (so they read as "known" but carry no evidence). */
export const FILL_WEIGHT = 1e-4;

export class SparseTsdf {
  readonly voxel: number;
  readonly trunc: number;
  count = 0;
  /** Block coordinates, 3 per block. */
  coords: Int32Array;
  tsdf: Float32Array;
  weight: Float32Array;
  /** Set when an allocation was refused because the block budget ran out. */
  overflow = false;
  private keys: Int32Array;
  private vals: Int32Array;
  private shift: number;
  private cap: number;
  private readonly maxBlocks: number;

  constructor(voxel: number, trunc: number, maxBlocks = 60000) {
    this.voxel = voxel;
    this.trunc = trunc;
    this.maxBlocks = maxBlocks;
    this.cap = 256;
    this.coords = new Int32Array(this.cap * 3);
    this.tsdf = new Float32Array(this.cap * BS3);
    this.weight = new Float32Array(this.cap * BS3);
    this.shift = 32 - 12;
    this.keys = new Int32Array(1 << 12).fill(-1);
    this.vals = new Int32Array(1 << 12);
  }

  /** Bytes held by the volume. */
  get bytes(): number {
    return this.tsdf.byteLength + this.weight.byteLength + this.coords.byteLength + this.keys.byteLength * 2;
  }

  block(bx: number, by: number, bz: number): number {
    const x = bx + KEY_OFF, y = by + KEY_OFF, z = bz + KEY_OFF;
    if ((x | y | z) < 0 || x > 1023 || y > 1023 || z > 1023) return -1;
    const key = x | (y << 10) | (z << 20);
    const keys = this.keys, m = keys.length - 1;
    let h = Math.imul(key, 0x9e3779b1) >>> this.shift;
    for (;;) {
      const k = keys[h];
      if (k === key) return this.vals[h];
      if (k === -1) return -1;
      h = (h + 1) & m;
    }
  }

  ensure(bx: number, by: number, bz: number): number {
    const x = bx + KEY_OFF, y = by + KEY_OFF, z = bz + KEY_OFF;
    if ((x | y | z) < 0 || x > 1023 || y > 1023 || z > 1023) return -1;
    const key = x | (y << 10) | (z << 20);
    let keys = this.keys, m = keys.length - 1;
    let h = Math.imul(key, 0x9e3779b1) >>> this.shift;
    for (;;) {
      const k = keys[h];
      if (k === key) return this.vals[h];
      if (k === -1) break;
      h = (h + 1) & m;
    }
    if (this.count >= this.maxBlocks) {
      this.overflow = true;
      return -1;
    }
    if (this.count === this.cap) this.grow();
    const id = this.count++;
    this.coords[id * 3] = bx; this.coords[id * 3 + 1] = by; this.coords[id * 3 + 2] = bz;
    keys[h] = key;
    this.vals[h] = id;
    if (this.count * 2 > keys.length) this.rehash();
    return id;
  }

  private grow(): void {
    const cap = Math.min(this.maxBlocks, Math.max(this.cap + 256, Math.floor(this.cap * 1.6)));
    const c = new Int32Array(cap * 3); c.set(this.coords); this.coords = c;
    const t = new Float32Array(cap * BS3); t.set(this.tsdf); this.tsdf = t;
    const w = new Float32Array(cap * BS3); w.set(this.weight); this.weight = w;
    this.cap = cap;
  }

  private rehash(): void {
    const n = this.keys.length * 2;
    this.shift--;
    const keys = new Int32Array(n).fill(-1), vals = new Int32Array(n), m = n - 1;
    for (let id = 0; id < this.count; id++) {
      const key = (this.coords[id * 3] + KEY_OFF) | ((this.coords[id * 3 + 1] + KEY_OFF) << 10) | ((this.coords[id * 3 + 2] + KEY_OFF) << 20);
      let h = Math.imul(key, 0x9e3779b1) >>> this.shift;
      while (keys[h] !== -1) h = (h + 1) & m;
      keys[h] = key; vals[h] = id;
    }
    this.keys = keys; this.vals = vals;
  }

  /**
   * Projective integration of one depth map. `wt` is the per-pixel confidence (0 = ignore the pixel).
   * Voxels well in front of the measured surface are pulled towards "free" with weight wt·carve, which erases
   * floaters left by other views. `far` limits how far a measurement is believed.
   */
  integrate(cam: DepthCam, depth: Float32Array, wt: Float32Array, carve: number, far: number): void {
    const { R, t, fx, fy, cx, cy, w, h } = cam;
    const voxel = this.voxel, trunc = this.trunc, bw = BS * voxel, inv = 1 / bw;
    // 1. allocate blocks along every measured pixel's truncation band
    const steps = Math.max(2, Math.ceil((2 * trunc) / (bw * 0.5)));
    for (let v = 0; v < h; v++) {
      const ry = (v + 0.5 - cy) / fy;
      for (let u = 0; u < w; u++) {
        const i = v * w + u;
        const z = depth[i];
        if (!(z > 0) || z > far || !(wt[i] > 0)) continue;
        const rx = (u + 0.5 - cx) / fx;
        const dx = R[0] * rx + R[1] * ry + R[2], dy = R[3] * rx + R[4] * ry + R[5], dz = R[6] * rx + R[7] * ry + R[8];
        let lx = 1e9, ly = 0, lz = 0;
        for (let s = 0; s <= steps; s++) {
          const zz = z - trunc + (2 * trunc * s) / steps;
          const bx = Math.floor((t[0] + dx * zz) * inv), by = Math.floor((t[1] + dy * zz) * inv), bz = Math.floor((t[2] + dz * zz) * inv);
          if (bx === lx && by === ly && bz === lz) continue;
          lx = bx; ly = by; lz = bz;
          this.ensure(bx, by, bz);
        }
      }
    }
    // 2. update every allocated block inside the frustum
    const tsdf = this.tsdf, weight = this.weight, coords = this.coords;
    const rad = bw * 0.87; // half diagonal
    const half = (BS - 1) * 0.5 * voxel;
    const ax = R[0] * voxel, ay = R[3] * voxel, az = R[6] * voxel; // camera-space step for +1 voxel in world x
    for (let b = 0; b < this.count; b++) {
      const ox = coords[b * 3] * bw, oy = coords[b * 3 + 1] * bw, oz = coords[b * 3 + 2] * bw;
      // block centre in camera space
      const gx = ox + half - t[0], gy = oy + half - t[1], gz = oz + half - t[2];
      const ccx = R[0] * gx + R[3] * gy + R[6] * gz, ccy = R[1] * gx + R[4] * gy + R[7] * gz, ccz = R[2] * gx + R[5] * gy + R[8] * gz;
      if (ccz < -rad || ccz - rad > far + trunc) continue;
      const zn = Math.max(ccz, 0.05);
      const mu = (rad * fx) / zn + 1, mv = (rad * fy) / zn + 1;
      if (ccz > rad) {
        const pu = (fx * ccx) / ccz + cx, pv = (fy * ccy) / ccz + cy;
        if (pu < -mu || pu > w + mu || pv < -mv || pv > h + mv) continue;
      }
      let o = b * BS3;
      for (let k = 0; k < BS; k++) {
        const wz = oz + k * voxel - t[2];
        for (let j = 0; j < BS; j++) {
          const wy = oy + j * voxel - t[1];
          const wx = ox - t[0];
          let px = R[0] * wx + R[3] * wy + R[6] * wz, py = R[1] * wx + R[4] * wy + R[7] * wz, pz = R[2] * wx + R[5] * wy + R[8] * wz;
          for (let i = 0; i < BS; i++, o++, px += ax, py += ay, pz += az) {
            if (pz < 0.05) continue;
            const u = (fx * px) / pz + cx, v = (fy * py) / pz + cy;
            if (u < 0 || v < 0 || u >= w || v >= h) continue;
            const pi = (v | 0) * w + (u | 0);
            const d = depth[pi];
            if (!(d > 0) || d > far) continue;
            let ww = wt[pi];
            if (!(ww > 0)) continue;
            const sdf = d - pz;
            if (sdf < -trunc) continue;
            let val: number;
            if (sdf >= trunc) {
              val = 1;
              ww *= carve;
              if (ww <= 0) continue;
            } else {
              val = sdf / trunc;
              if (val < 0) ww *= 1 + 0.8 * val; // fade out behind the surface
            }
            const W = weight[o];
            tsdf[o] = (tsdf[o] * W + val * ww) / (W + ww);
            weight[o] = W + ww;
          }
        }
      }
    }
  }

  /** Copy the (BS+lo+hi)³ neighbourhood of block b into the given buffers (unknown voxels: weight 0). */
  private gather(b: number, lo: number, hi: number, bt: Float32Array, bwt: Float32Array): void {
    const n = BS + lo + hi;
    const bx = this.coords[b * 3], by = this.coords[b * 3 + 1], bz = this.coords[b * 3 + 2];
    const tsdf = this.tsdf, weight = this.weight;
    bwt.fill(0);
    for (let dz = lo ? -1 : 0; dz <= (hi ? 1 : 0); dz++)
      for (let dy = lo ? -1 : 0; dy <= (hi ? 1 : 0); dy++)
        for (let dx = lo ? -1 : 0; dx <= (hi ? 1 : 0); dx++) {
          const nb = dx === 0 && dy === 0 && dz === 0 ? b : this.block(bx + dx, by + dy, bz + dz);
          if (nb < 0) continue;
          const x0 = dx < 0 ? BS - lo : 0, x1 = dx > 0 ? hi : dx < 0 ? BS : BS;
          const y0 = dy < 0 ? BS - lo : 0, y1 = dy > 0 ? hi : BS;
          const z0 = dz < 0 ? BS - lo : 0, z1 = dz > 0 ? hi : BS;
          for (let z = z0; z < z1; z++) {
            const tz = z + dz * BS + lo;
            for (let y = y0; y < y1; y++) {
              const ty = y + dy * BS + lo;
              let s = nb * BS3 + (z * BS + y) * BS + x0;
              let d = (tz * n + ty) * n + x0 + dx * BS + lo;
              for (let x = x0; x < x1; x++, s++, d++) {
                bt[d] = tsdf[s];
                bwt[d] = weight[s];
              }
            }
          }
        }
  }

  /** Allocate the face neighbours of every block that contains a surface crossing, so holes can be bridged. */
  padSurfaceBlocks(): void {
    const n0 = this.count;
    for (let b = 0; b < n0; b++) {
      const o = b * BS3;
      let pos = false, neg = false;
      for (let i = 0; i < BS3; i++) {
        if (this.weight[o + i] > 0) {
          if (this.tsdf[o + i] < 0) neg = true; else if (this.tsdf[o + i] < 0.999) pos = true;
        }
      }
      if (!(pos && neg)) continue;
      const bx = this.coords[b * 3], by = this.coords[b * 3 + 1], bz = this.coords[b * 3 + 2];
      this.ensure(bx - 1, by, bz); this.ensure(bx + 1, by, bz);
      this.ensure(bx, by - 1, bz); this.ensure(bx, by + 1, bz);
      this.ensure(bx, by, bz - 1); this.ensure(bx, by, bz + 1);
    }
  }

  /**
   * Grow the known region by `iters` voxels: an unknown voxel next to known ones takes their mean value.
   * This bridges holes up to ~2·iters voxels wide with a smooth continuation of the surrounding surface.
   */
  fill(iters: number): void {
    const n = BS + 2, n2 = n * n;
    const bt = new Float32Array(n * n * n), bwt = new Float32Array(n * n * n);
    for (let it = 0; it < iters; it++) {
      const idx: number[] = [], val: number[] = [];
      for (let b = 0; b < this.count; b++) {
        const o = b * BS3;
        let any = false;
        for (let i = 0; i < BS3; i++) if (this.weight[o + i] === 0) { any = true; break; }
        if (!any) continue;
        this.gather(b, 1, 1, bt, bwt);
        for (let z = 0; z < BS; z++)
          for (let y = 0; y < BS; y++)
            for (let x = 0; x < BS; x++) {
              const c = ((z + 1) * n + y + 1) * n + x + 1;
              if (bwt[c] !== 0) continue;
              let s = 0, k = 0;
              if (bwt[c - 1] > 0) { s += bt[c - 1]; k++; }
              if (bwt[c + 1] > 0) { s += bt[c + 1]; k++; }
              if (bwt[c - n] > 0) { s += bt[c - n]; k++; }
              if (bwt[c + n] > 0) { s += bt[c + n]; k++; }
              if (bwt[c - n2] > 0) { s += bt[c - n2]; k++; }
              if (bwt[c + n2] > 0) { s += bt[c + n2]; k++; }
              // require two known neighbours: a single one only extrudes the boundary without bridging anything
              if (k >= 2) { idx.push(o + (z * BS + y) * BS + x); val.push(s / k); }
            }
      }
      if (!idx.length) break;
      for (let i = 0; i < idx.length; i++) { this.tsdf[idx[i]] = val[i]; this.weight[idx[i]] = FILL_WEIGHT; }
    }
  }

  /** One pass of a 3×3×3 binomial blur over known voxels (normalised over the known neighbours). */
  smooth(amount = 1): void {
    const n = BS + 2, n2 = n * n;
    const bt = new Float32Array(n * n * n), bwt = new Float32Array(n * n * n);
    const tx = new Float32Array(n * n * n), wx = new Float32Array(n * n * n);
    const out = new Float32Array(this.count * BS3);
    for (let b = 0; b < this.count; b++) {
      this.gather(b, 1, 1, bt, bwt);
      const N = n * n * n;
      for (let i = 0; i < N; i++) { const k = bwt[i] > 0 ? 1 : 0; bwt[i] = k; bt[i] = k ? bt[i] : 0; }
      // separable [1 2 1] along x, y, z carrying the known-mask as normaliser
      for (let i = 1; i < N - 1; i++) { tx[i] = bt[i - 1] + 2 * bt[i] + bt[i + 1]; wx[i] = bwt[i - 1] + 2 * bwt[i] + bwt[i + 1]; }
      for (let i = n; i < N - n; i++) { bt[i] = tx[i - n] + 2 * tx[i] + tx[i + n]; bwt[i] = wx[i - n] + 2 * wx[i] + wx[i + n]; }
      const o = b * BS3;
      for (let z = 0; z < BS; z++)
        for (let y = 0; y < BS; y++)
          for (let x = 0; x < BS; x++) {
            const c = ((z + 1) * n + y + 1) * n + x + 1, d = o + (z * BS + y) * BS + x;
            if (!(this.weight[d] > 0)) { out[d] = this.tsdf[d]; continue; }
            const s = bt[c - n2] + 2 * bt[c] + bt[c + n2], k = bwt[c - n2] + 2 * bwt[c] + bwt[c + n2];
            const m = k > 0 ? s / k : this.tsdf[d];
            out[d] = this.tsdf[d] + amount * (m - this.tsdf[d]);
          }
    }
    this.tsdf.set(out);
  }

  /**
   * Zero level set by marching tetrahedra (Kuhn subdivision: six tetrahedra per cell, consistent across cells,
   * no ambiguous cases). Only cells whose eight corners are all known produce surface. Triangles are wound so
   * their normal points into free space.
   */
  extract(): RawMesh {
    const n = BS + 1, voxel = this.voxel;
    const bt = new Float32Array(n * n * n), bwt = new Float32Array(n * n * n);
    let pos = new Float32Array(3 * 65536), conf = new Float32Array(65536), nv = 0;
    let idx = new Uint32Array(3 * 131072), ni = 0;
    const vmap = new Map<number, number>();
    const TETS = [0, 1, 3, 7, 0, 1, 5, 7, 0, 2, 3, 7, 0, 2, 6, 7, 0, 4, 5, 7, 0, 4, 6, 7];
    const cornerOff = new Int32Array(8);
    for (let c = 0; c < 8; c++) cornerOff[c] = (((c >> 2) & 1) * n + ((c >> 1) & 1)) * n + (c & 1);
    const f = new Float64Array(8), cw = new Float64Array(8);
    const G = 4096;
    const tv = [0, 0, 0, 0];
    for (let b = 0; b < this.count; b++) {
      const o = b * BS3;
      // quick reject: block (plus its +1 border) needs both signs; test the block itself cheaply first
      let hasNeg = false, hasPos = false;
      this.gather(b, 0, 1, bt, bwt);
      const N = n * n * n;
      for (let i = 0; i < N; i++) if (bwt[i] > 0) { if (bt[i] < 0) hasNeg = true; else hasPos = true; }
      if (!(hasNeg && hasPos)) continue;
      void o;
      const bx = this.coords[b * 3] * BS, by = this.coords[b * 3 + 1] * BS, bz = this.coords[b * 3 + 2] * BS;
      for (let z = 0; z < BS; z++)
        for (let y = 0; y < BS; y++)
          for (let x = 0; x < BS; x++) {
            const c0 = (z * n + y) * n + x;
            let known = true, neg = 0;
            for (let c = 0; c < 8; c++) {
              const w = bwt[c0 + cornerOff[c]];
              if (!(w > 0)) { known = false; break; }
              const v = bt[c0 + cornerOff[c]];
              f[c] = v; cw[c] = w;
              if (v < 0) neg++;
            }
            if (!known || neg === 0 || neg === 8) continue;
            const vert = (ca: number, cb: number): number => {
              // edge from corner ca to cb, ca ⊂ cb bitwise
              const lx = bx + x + (ca & 1), ly = by + y + ((ca >> 1) & 1), lz = bz + z + ((ca >> 2) & 1);
              const key = (((lx + G) * 8192 + (ly + G)) * 8192 + (lz + G)) * 8 + (cb ^ ca);
              const e = vmap.get(key);
              if (e !== undefined) return e;
              const fa = f[ca], fb = f[cb];
              let tt = fa / (fa - fb);
              if (!(tt >= 0)) tt = 0; else if (tt > 1) tt = 1;
              const d = cb ^ ca;
              if (nv * 3 + 3 > pos.length) {
                const p2 = new Float32Array(pos.length * 2); p2.set(pos); pos = p2;
                const c2 = new Float32Array(conf.length * 2); c2.set(conf); conf = c2;
              }
              pos[nv * 3] = (lx + tt * (d & 1)) * voxel;
              pos[nv * 3 + 1] = (ly + tt * ((d >> 1) & 1)) * voxel;
              pos[nv * 3 + 2] = (lz + tt * ((d >> 2) & 1)) * voxel;
              conf[nv] = Math.min(cw[ca], cw[cb]);
              vmap.set(key, nv);
              return nv++;
            };
            for (let ti = 0; ti < 24; ti += 4) {
              let m = 0;
              for (let q = 0; q < 4; q++) if (f[TETS[ti + q]] < 0) m |= 1 << q;
              if (m === 0 || m === 15) continue;
              // list inside (neg) and outside corners of the tet
              let nin = 0, nout = 0;
              const inn = tv; // reuse
              const ins: number[] = [], outs: number[] = [];
              for (let q = 0; q < 4; q++) (m & (1 << q) ? ins : outs).push(TETS[ti + q]);
              nin = ins.length; nout = outs.length; void inn;
              const e = (a: number, c: number): number => (a < c ? vert(a, c) : vert(c, a));
              let tris: number[];
              if (nin === 1) tris = [e(ins[0], outs[0]), e(ins[0], outs[1]), e(ins[0], outs[2])];
              else if (nout === 1) tris = [e(outs[0], ins[0]), e(outs[0], ins[1]), e(outs[0], ins[2])];
              else {
                const a = e(ins[0], outs[0]), bq = e(ins[0], outs[1]), c = e(ins[1], outs[1]), d = e(ins[1], outs[0]);
                tris = [a, bq, c, a, c, d];
              }
              // direction from inside to outside corners (cell units)
              let ox = 0, oy = 0, oz = 0;
              for (const c of outs) { ox += (c & 1) / nout; oy += ((c >> 1) & 1) / nout; oz += ((c >> 2) & 1) / nout; }
              for (const c of ins) { ox -= (c & 1) / nin; oy -= ((c >> 1) & 1) / nin; oz -= ((c >> 2) & 1) / nin; }
              for (let k = 0; k < tris.length; k += 3) {
                let i0 = tris[k], i1 = tris[k + 1], i2 = tris[k + 2];
                if (i0 === i1 || i1 === i2 || i0 === i2) continue;
                const ux = pos[i1 * 3] - pos[i0 * 3], uy = pos[i1 * 3 + 1] - pos[i0 * 3 + 1], uz = pos[i1 * 3 + 2] - pos[i0 * 3 + 2];
                const vx = pos[i2 * 3] - pos[i0 * 3], vy = pos[i2 * 3 + 1] - pos[i0 * 3 + 1], vz = pos[i2 * 3 + 2] - pos[i0 * 3 + 2];
                const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                if (nx * ox + ny * oy + nz * oz < 0) { const s = i1; i1 = i2; i2 = s; }
                if (ni + 3 > idx.length) { const i3 = new Uint32Array(idx.length * 2); i3.set(idx); idx = i3; }
                idx[ni++] = i0; idx[ni++] = i1; idx[ni++] = i2;
              }
            }
          }
    }
    return { positions: pos.slice(0, nv * 3), indices: idx.slice(0, ni), conf: conf.slice(0, nv), vertexCount: nv, triCount: ni / 3 };
  }
}
