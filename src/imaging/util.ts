/**
 * Low level building blocks shared by the imaging module.
 * Everything works on planar Float32Array / Uint8Array buffers, no DOM.
 */

/** Deterministic 32-bit PRNG (mulberry32). Returns a function yielding uint32. */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
}

/**
 * Box blur (mean filter) of radius r with windows truncated at the borders
 * (each output is the mean of the samples that actually exist).
 * `dst` may alias `src`. `tmp` must not alias either. Returns dst.
 */
export function boxBlur(
  src: Float32Array,
  w: number,
  h: number,
  r: number,
  dst: Float32Array = new Float32Array(w * h),
  tmp: Float32Array = new Float32Array(w * h),
): Float32Array {
  if (r <= 0) {
    if (dst !== src) dst.set(src);
    return dst;
  }
  const rx = Math.min(r, w - 1);
  const ry = Math.min(r, h - 1);
  // horizontal: src -> tmp
  for (let y = 0; y < h; y++) {
    const off = y * w;
    let sum = 0;
    for (let i = 0; i <= rx; i++) sum += src[off + i];
    for (let x = 0; x < w; x++) {
      const lo = x - rx;
      const hi = x + rx;
      const cnt = (hi < w ? hi : w - 1) - (lo > 0 ? lo : 0) + 1;
      tmp[off + x] = sum / cnt;
      if (hi + 1 < w) sum += src[off + hi + 1];
      if (lo >= 0) sum -= src[off + lo];
    }
  }
  // vertical: tmp -> dst, using running column sums
  const col = new Float64Array(w);
  for (let y = 0; y <= ry; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) col[x] += tmp[off + x];
  }
  for (let y = 0; y < h; y++) {
    const lo = y - ry;
    const hi = y + ry;
    const inv = 1 / ((hi < h ? hi : h - 1) - (lo > 0 ? lo : 0) + 1);
    const off = y * w;
    for (let x = 0; x < w; x++) dst[off + x] = col[x] * inv;
    if (hi + 1 < h) {
      const o2 = (hi + 1) * w;
      for (let x = 0; x < w; x++) col[x] += tmp[o2 + x];
    }
    if (lo >= 0) {
      const o2 = lo * w;
      for (let x = 0; x < w; x++) col[x] -= tmp[o2 + x];
    }
  }
  return dst;
}

const EDT_INF = 1e9;

/**
 * Exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
 * For every pixel returns the squared distance to the nearest pixel where `on[i] !== 0`
 * (0 on feature pixels). If there are no features all values are ~1e18.
 */
export function edtSq(on: Uint8Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  // pass 1: vertical 1D distances
  for (let x = 0; x < w; x++) out[x] = on[x] ? 0 : EDT_INF;
  for (let y = 1; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) out[o + x] = on[o + x] ? 0 : out[o + x - w] + 1;
  }
  for (let y = h - 2; y >= 0; y--) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const v = out[o + x + w] + 1;
      if (v < out[o + x]) out[o + x] = v;
    }
  }
  // pass 2: horizontal lower envelope of parabolas
  const f = new Float64Array(w);
  const v = new Int32Array(w);
  const z = new Float64Array(w + 1);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const g = out[o + x];
      f[x] = g >= EDT_INF ? 1e18 : g * g;
    }
    let k = 0;
    v[0] = 0;
    z[0] = -Infinity;
    z[1] = Infinity;
    for (let q = 1; q < w; q++) {
      const fq = f[q] + q * q;
      let p = v[k];
      let s = (fq - (f[p] + p * p)) / (2 * q - 2 * p);
      while (s <= z[k]) {
        k--;
        p = v[k];
        s = (fq - (f[p] + p * p)) / (2 * q - 2 * p);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < w; q++) {
      while (z[k + 1] < q) k++;
      const p = v[k];
      out[o + q] = (q - p) * (q - p) + f[p];
    }
  }
  return out;
}

/**
 * Push-pull hole filling. `chans` are planar channels of size w*h, `weight` is the
 * per-pixel confidence 0..1 (1 = known, 0 = unknown). Unknown / low-confidence pixels are
 * replaced (blended by 1-weight) with a smooth interpolation of the known ones. In place.
 * `relax` > 0 runs that many Laplace smoothing sweeps over the unknown pixels at every level
 * (membrane-like interpolation; used for depth).
 */
export function pushPull(chans: Float32Array[], weight: Float32Array, w: number, h: number, relax = 0): void {
  const n = w * h;
  let need = false;
  for (let i = 0; i < n; i++) {
    if (weight[i] < 1) {
      need = true;
      break;
    }
  }
  if (!need || (w === 1 && h === 1)) return;
  const W = (w + 1) >> 1;
  const H = (h + 1) >> 1;
  const N = W * H;
  const cw = new Float32Array(N);
  const cc: Float32Array[] = chans.map(() => new Float32Array(N));
  const nc = chans.length;
  for (let Y = 0; Y < H; Y++) {
    const y0 = Y * 2;
    const y1 = y0 + 1 < h ? y0 + 1 : y0;
    for (let X = 0; X < W; X++) {
      const x0 = X * 2;
      const x1 = x0 + 1 < w ? x0 + 1 : x0;
      const i00 = y0 * w + x0;
      const i01 = y0 * w + x1;
      const i10 = y1 * w + x0;
      const i11 = y1 * w + x1;
      const w00 = weight[i00];
      const w01 = x1 !== x0 ? weight[i01] : 0;
      const w10 = y1 !== y0 ? weight[i10] : 0;
      const w11 = x1 !== x0 && y1 !== y0 ? weight[i11] : 0;
      const sw = w00 + w01 + w10 + w11;
      const I = Y * W + X;
      if (sw > 1e-6) {
        const inv = 1 / sw;
        for (let c = 0; c < nc; c++) {
          const ch = chans[c];
          cc[c][I] = (ch[i00] * w00 + ch[i01] * w01 + ch[i10] * w10 + ch[i11] * w11) * inv;
        }
        cw[I] = sw > 1 ? 1 : sw;
      }
    }
  }
  let anyKnown = false;
  for (let i = 0; i < N; i++) {
    if (cw[i] > 0) {
      anyKnown = true;
      break;
    }
  }
  if (!anyKnown) return; // nothing known anywhere: leave the data untouched
  pushPull(cc, cw, W, H, relax);
  // pull: bilinear upsample of the coarse level into low-confidence pixels
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) * 0.5 - 0.5;
    let Y0 = Math.floor(fy);
    const ty = fy - Y0;
    let Y1 = Y0 + 1;
    if (Y0 < 0) Y0 = 0;
    if (Y1 > H - 1) Y1 = H - 1;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const wt = weight[i];
      if (wt >= 1) continue;
      const fx = (x + 0.5) * 0.5 - 0.5;
      let X0 = Math.floor(fx);
      const tx = fx - X0;
      let X1 = X0 + 1;
      if (X0 < 0) X0 = 0;
      if (X1 > W - 1) X1 = W - 1;
      const a = Y0 * W + X0;
      const b = Y0 * W + X1;
      const c2 = Y1 * W + X0;
      const d = Y1 * W + X1;
      // after the recursive call every coarse cell holds a valid value
      const wa = (1 - tx) * (1 - ty);
      const wb = tx * (1 - ty);
      const wc = (1 - tx) * ty;
      const wd = tx * ty;
      for (let c = 0; c < nc; c++) {
        const cch = cc[c];
        const up = cch[a] * wa + cch[b] * wb + cch[c2] * wc + cch[d] * wd;
        chans[c][i] = chans[c][i] * wt + up * (1 - wt);
      }
    }
  }
  if (relax > 0) {
    for (let it = 0; it < relax; it++) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (weight[i] >= 1) continue;
          const l = x > 0 ? i - 1 : i;
          const r = x < w - 1 ? i + 1 : i;
          const u = y > 0 ? i - w : i;
          const d = y < h - 1 ? i + w : i;
          const k = 1 - weight[i];
          for (let c = 0; c < nc; c++) {
            const ch = chans[c];
            const avg = (ch[l] + ch[r] + ch[u] + ch[d]) * 0.25;
            ch[i] += (avg - ch[i]) * k;
          }
        }
      }
    }
  }
}

export function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}
