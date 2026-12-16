import type { RgbaImage, GrayImage, Rect } from '../core/types';
import { boxBlur, edtSq, pushPull } from './util';
import { labelComponents, maskBounds } from './mask';
import { cropRgba, cropGray } from './resample';

export interface RefineAlphaOptions {
  /** Total width (px) of the unknown band straddling the coarse mask edge. Default scales with object size. */
  band?: number;
  /** Number of colour-model / smoothing iterations (default 3). */
  iterations?: number;
}

/**
 * Colour guided filter (He et al.) with the guide statistics precomputed once so that
 * each call only costs 8 box blurs. One application ≈ one Jacobi step of closed-form matting.
 */
class GuidedFilter {
  private mR: Float32Array;
  private mG: Float32Array;
  private mB: Float32Array;
  // inverse of (cov + eps I), symmetric: xx xy xz yy yz zz
  private i0: Float32Array;
  private i1: Float32Array;
  private i2: Float32Array;
  private i3: Float32Array;
  private i4: Float32Array;
  private i5: Float32Array;
  private s0: Float32Array;
  private s1: Float32Array;
  private s2: Float32Array;
  private s3: Float32Array;
  private tmp: Float32Array;

  constructor(
    private R: Float32Array,
    private G: Float32Array,
    private B: Float32Array,
    private w: number,
    private h: number,
    private r: number,
    eps: number,
  ) {
    const n = w * h;
    const tmp = (this.tmp = new Float32Array(n));
    const blur = (a: Float32Array) => boxBlur(a, w, h, r, a, tmp);
    const mR = (this.mR = blur(new Float32Array(R)));
    const mG = (this.mG = blur(new Float32Array(G)));
    const mB = (this.mB = blur(new Float32Array(B)));
    const prod = (a: Float32Array, b: Float32Array) => {
      const o = new Float32Array(n);
      for (let i = 0; i < n; i++) o[i] = a[i] * b[i];
      return blur(o);
    };
    const rr = prod(R, R);
    const rg = prod(R, G);
    const rb = prod(R, B);
    const gg = prod(G, G);
    const gb = prod(G, B);
    const bb = prod(B, B);
    for (let i = 0; i < n; i++) {
      const a = rr[i] - mR[i] * mR[i] + eps;
      const b = rg[i] - mR[i] * mG[i];
      const c = rb[i] - mR[i] * mB[i];
      const d = gg[i] - mG[i] * mG[i] + eps;
      const e = gb[i] - mG[i] * mB[i];
      const f = bb[i] - mB[i] * mB[i] + eps;
      const A = d * f - e * e;
      const Bc = c * e - b * f;
      const C = b * e - c * d;
      const det = a * A + b * Bc + c * C;
      const inv = 1 / det;
      rr[i] = A * inv;
      rg[i] = Bc * inv;
      rb[i] = C * inv;
      gg[i] = (a * f - c * c) * inv;
      gb[i] = (b * c - a * e) * inv;
      bb[i] = (a * d - b * b) * inv;
    }
    this.i0 = rr;
    this.i1 = rg;
    this.i2 = rb;
    this.i3 = gg;
    this.i4 = gb;
    this.i5 = bb;
    this.s0 = new Float32Array(n);
    this.s1 = new Float32Array(n);
    this.s2 = new Float32Array(n);
    this.s3 = new Float32Array(n);
  }

  /** Filters p in place. */
  apply(p: Float32Array): void {
    const { R, G, B, w, h, r, mR, mG, mB, i0, i1, i2, i3, i4, i5, s0, s1, s2, s3, tmp } = this;
    const n = w * h;
    for (let i = 0; i < n; i++) {
      const v = p[i];
      s0[i] = R[i] * v;
      s1[i] = G[i] * v;
      s2[i] = B[i] * v;
    }
    boxBlur(s0, w, h, r, s0, tmp);
    boxBlur(s1, w, h, r, s1, tmp);
    boxBlur(s2, w, h, r, s2, tmp);
    boxBlur(p, w, h, r, s3, tmp);
    for (let i = 0; i < n; i++) {
      const mp = s3[i];
      const cr = s0[i] - mR[i] * mp;
      const cg = s1[i] - mG[i] * mp;
      const cb = s2[i] - mB[i] * mp;
      const ar = i0[i] * cr + i1[i] * cg + i2[i] * cb;
      const ag = i1[i] * cr + i3[i] * cg + i4[i] * cb;
      const ab = i2[i] * cr + i4[i] * cg + i5[i] * cb;
      s0[i] = ar;
      s1[i] = ag;
      s2[i] = ab;
      s3[i] = mp - ar * mR[i] - ag * mG[i] - ab * mB[i];
    }
    boxBlur(s0, w, h, r, s0, tmp);
    boxBlur(s1, w, h, r, s1, tmp);
    boxBlur(s2, w, h, r, s2, tmp);
    boxBlur(s3, w, h, r, s3, tmp);
    for (let i = 0; i < n; i++) p[i] = s0[i] * R[i] + s1[i] * G[i] + s2[i] * B[i] + s3[i];
  }
}

/**
 * Turns a coarse (soft or hard) mask into a near pixel-accurate alpha.
 *
 * 1. trimap from the coarse mask: sure-fg / sure-bg further than band/2 from its edge, unknown band between;
 * 2. in the band, iterate: local (windowed, alpha-weighted) Gaussian colour models of foreground and
 *    background -> per-pixel posterior with a distance prior from the coarse edge -> colour guided
 *    filter (snaps to image edges, removes noise). Thin structures (legs) keep their own colour
 *    statistics because the models are weighted by the current alpha, not only by the sure regions;
 * 3. speck / pin-hole removal on the resulting segmentation;
 * 4. sub-pixel edge: the 1-2 px rim is unmixed against clean fg / bg colours just beyond the edge.
 *
 * Sure regions are returned exactly 0 / 255.
 */
export function refineAlpha(rgba: RgbaImage, coarse: GrayImage, opts?: RefineAlphaOptions): GrayImage {
  const W = rgba.width;
  const H = rgba.height;
  if (coarse.width !== W || coarse.height !== H) throw new Error('refineAlpha: mask size mismatch');
  const N = W * H;
  const out = new Uint8Array(N);
  const cd = coarse.data;
  let area = 0;
  let bx0 = W;
  let by0 = H;
  let bx1 = -1;
  let by1 = -1;
  for (let y = 0; y < H; y++) {
    const o = y * W;
    for (let x = 0; x < W; x++) {
      if (cd[o + x] >= 128) {
        area++;
        if (x < bx0) bx0 = x;
        if (x > bx1) bx1 = x;
        if (y < by0) by0 = y;
        if (y > by1) by1 = y;
      }
    }
  }
  if (area === 0) return { width: W, height: H, data: out };
  if (area === N) return { width: W, height: H, data: out.fill(255) };

  let band = opts?.band ?? Math.round(Math.sqrt(area) * 0.06);
  if (opts?.band === undefined) band = Math.min(40, Math.max(6, band));
  const r = Math.max(1, band / 2);
  const iterations = Math.max(1, opts?.iterations ?? 3);
  const Rb = Math.max(2, Math.round(r * 1.5)); // local colour-model radius (applied twice)
  const pad = Math.ceil(r) + 2 * Rb + 3;

  // ---- work window ----
  const x0 = Math.max(0, bx0 - pad);
  const y0 = Math.max(0, by0 - pad);
  const x1 = Math.min(W, bx1 + 1 + pad);
  const y1 = Math.min(H, by1 + 1 + pad);
  const w = x1 - x0;
  const h = y1 - y0;
  const n = w * h;

  const hard = new Uint8Array(n);
  const inv = new Uint8Array(n);
  const R = new Float32Array(n);
  const G = new Float32Array(n);
  const B = new Float32Array(n);
  const src = rgba.data;
  const k255 = 1 / 255;
  for (let y = 0; y < h; y++) {
    const so = (y + y0) * W + x0;
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const on = cd[so + x] >= 128 ? 1 : 0;
      hard[o + x] = on;
      inv[o + x] = 1 - on;
      const s4 = (so + x) * 4;
      R[o + x] = src[s4] * k255;
      G[o + x] = src[s4 + 1] * k255;
      B[o + x] = src[s4 + 2] * k255;
    }
  }
  const dOut = edtSq(hard, w, h); // >0 on bg pixels
  const dIn = edtSq(inv, w, h); // >0 on fg pixels

  // state: 0 sure bg, 1 unknown, 2 sure fg ; prior logit from signed distance
  const state = new Uint8Array(n);
  const prior = new Float32Array(n);
  const a = new Float32Array(n);
  const r2 = r * r;
  const PRIOR_K = 2;
  let unknown = 0;
  for (let i = 0; i < n; i++) {
    if (hard[i]) {
      if (dIn[i] > r2) {
        state[i] = 2;
        a[i] = 1;
      } else {
        state[i] = 1;
        const s = Math.sqrt(dIn[i]) - 0.5;
        prior[i] = (PRIOR_K * s) / r;
        a[i] = 0.5 + (0.5 * s) / r;
        unknown++;
      }
    } else if (dOut[i] > r2) {
      state[i] = 0;
    } else {
      state[i] = 1;
      const s = Math.sqrt(dOut[i]) - 0.5;
      prior[i] = (-PRIOR_K * s) / r;
      a[i] = 0.5 - (0.5 * s) / r;
      unknown++;
    }
  }

  if (unknown > 0) {
    const tmp = new Float32Array(n);
    const gf = new GuidedFilter(R, G, B, w, h, Math.max(1, Math.min(3, Math.round(r / 2))), 2e-4);
    const I2 = new Float32Array(n);
    for (let i = 0; i < n; i++) I2[i] = R[i] * R[i] + G[i] * G[i] + B[i] * B[i];
    const fW = new Float32Array(n);
    const fR = new Float32Array(n);
    const fG = new Float32Array(n);
    const fB = new Float32Array(n);
    const f2 = new Float32Array(n);
    const bW = new Float32Array(n);
    const bR = new Float32Array(n);
    const bG = new Float32Array(n);
    const bB = new Float32Array(n);
    const b2 = new Float32Array(n);
    const blur2 = (p: Float32Array) => {
      boxBlur(p, w, h, Rb, p, tmp);
      boxBlur(p, w, h, Rb, p, tmp);
    };
    const V0 = (3 / 255) * (3 / 255);
    const SEP_K = 2;
    const MF_ITERS = 3;
    const MF_DATA = 1;
    const MF_GF = 1;
    const MF_BETA = 3;
    const lg = new Float32Array(n);
    const clampKnown = () => {
      for (let i = 0; i < n; i++) {
        const s = state[i];
        if (s === 0) a[i] = 0;
        else if (s === 2) a[i] = 1;
        else {
          const v = a[i];
          a[i] = v < 0 ? 0 : v > 1 ? 1 : v;
        }
      }
    };
    for (let it = 0; it < iterations; it++) {
      for (let i = 0; i < n; i++) {
        const al = a[i];
        let wf = al * al;
        let wb = (1 - al) * (1 - al);
        if (it === 0 && state[i] === 1) {
          // first pass: the band is not trustworthy yet, models come (almost) only from sure regions
          wf *= 0.03;
          wb *= 0.03;
        }
        fW[i] = wf;
        fR[i] = wf * R[i];
        fG[i] = wf * G[i];
        fB[i] = wf * B[i];
        f2[i] = wf * I2[i];
        bW[i] = wb;
        bR[i] = wb * R[i];
        bG[i] = wb * G[i];
        bB[i] = wb * B[i];
        b2[i] = wb * I2[i];
      }
      blur2(fW);
      blur2(fR);
      blur2(fG);
      blur2(fB);
      blur2(f2);
      blur2(bW);
      blur2(bR);
      blur2(bG);
      blur2(bB);
      blur2(b2);
      for (let i = 0; i < n; i++) {
        if (state[i] !== 1) continue;
        const wf = fW[i];
        const wb = bW[i];
        let logit = prior[i];
        if (wf > 1e-4 && wb > 1e-4) {
          const kf = 1 / wf;
          const kb = 1 / wb;
          const mfr = fR[i] * kf;
          const mfg = fG[i] * kf;
          const mfb = fB[i] * kf;
          const mbr = bR[i] * kb;
          const mbg = bG[i] * kb;
          const mbb = bB[i] * kb;
          let vf = (f2[i] * kf - (mfr * mfr + mfg * mfg + mfb * mfb)) / 3;
          let vb = (b2[i] * kb - (mbr * mbr + mbg * mbg + mbb * mbb)) / 3;
          vf = (vf > 0 ? vf : 0) + V0;
          vb = (vb > 0 ? vb : 0) + V0;
          const pr = R[i];
          const pg = G[i];
          const pb = B[i];
          const df = (pr - mfr) * (pr - mfr) + (pg - mfg) * (pg - mfg) + (pb - mfb) * (pb - mfb);
          const db = (pr - mbr) * (pr - mbr) + (pg - mbg) * (pg - mbg) + (pb - mbb) * (pb - mbb);
          let llr = db / (2 * vb) + 1.5 * Math.log(vb) - df / (2 * vf) - 1.5 * Math.log(vf);
          if (llr > 8) llr = 8;
          else if (llr < -8) llr = -8;
          // when the two local models overlap the likelihood ratio is mostly noise: trust the prior
          const mm = (mfr - mbr) * (mfr - mbr) + (mfg - mbg) * (mfg - mbg) + (mfb - mbb) * (mfb - mbb);
          const sep = mm / (vf + vb);
          logit += (llr * sep) / (sep + SEP_K);
        } else if (wf <= 1e-4 && wb > 1e-4) logit -= 4;
        else if (wb <= 1e-4 && wf > 1e-4) logit += 4;
        lg[i] = logit;
        a[i] = 1 / (1 + Math.exp(-logit));
      }
      gf.apply(a);
      clampKnown();
      // mean-field smoothing (Potts prior): a pixel is pulled toward the majority of its
      // neighbourhood, which removes spikes / ragged edges while the data term keeps real edges
      for (let mf = 0; mf < MF_ITERS; mf++) {
        boxBlur(a, w, h, 1, f2, tmp);
        boxBlur(f2, w, h, 1, f2, tmp);
        for (let i = 0; i < n; i++) {
          if (state[i] !== 1) continue;
          const z = MF_DATA * lg[i] + MF_GF * (2 * a[i] - 1) + MF_BETA * (2 * f2[i] - 1);
          a[i] = 1 / (1 + Math.exp(-z));
        }
      }
    }
    // final de-spike: majority vote in a small triangular window
    boxBlur(a, w, h, 1, f2, tmp);
    boxBlur(f2, w, h, 1, f2, tmp);
    for (let i = 0; i < n; i++) if (state[i] === 1) a[i] = f2[i];

    // ---- hard segmentation + speck / pin-hole cleanup ----
    const seg = new Uint8Array(n);
    for (let i = 0; i < n; i++) seg[i] = a[i] >= 0.5 ? 1 : 0;
    const minArea = Math.max(12, Math.round(area * 0.0015));
    cleanupSegmentation(seg, state, w, h, minArea);

    // ---- sub-pixel rim ----
    for (let i = 0; i < n; i++) inv[i] = 1 - seg[i];
    const eOut = edtSq(seg, w, h);
    const eIn = edtSq(inv, w, h);
    const RIM = 2.25;
    for (let i = 0; i < n; i++) {
      const wf = seg[i] ? (eIn[i] > RIM ? 1 : 0.02) : 0;
      const wb = seg[i] ? 0 : eOut[i] > RIM ? 1 : 0.02;
      fW[i] = wf;
      fR[i] = wf * R[i];
      fG[i] = wf * G[i];
      fB[i] = wf * B[i];
      bW[i] = wb;
      bR[i] = wb * R[i];
      bG[i] = wb * G[i];
      bB[i] = wb * B[i];
      f2[i] = seg[i];
    }
    const blurE = (p: Float32Array) => {
      boxBlur(p, w, h, 2, p, tmp);
      boxBlur(p, w, h, 2, p, tmp);
    };
    blurE(fW);
    blurE(fR);
    blurE(fG);
    blurE(fB);
    blurE(bW);
    blurE(bR);
    blurE(bG);
    blurE(bB);
    boxBlur(f2, w, h, 1, f2, tmp); // plain anti-aliased fallback
    const KC = 3 * (12 / 255) * (12 / 255);
    for (let i = 0; i < n; i++) {
      const fg = seg[i] === 1;
      const d2 = fg ? eIn[i] : eOut[i];
      if (d2 > RIM) {
        a[i] = fg ? 1 : 0;
        continue;
      }
      const soft = f2[i];
      let v = soft;
      const wf = fW[i];
      const wb = bW[i];
      if (wf > 1e-5 && wb > 1e-5) {
        const mfr = fR[i] / wf;
        const mfg = fG[i] / wf;
        const mfb = fB[i] / wf;
        const mbr = bR[i] / wb;
        const mbg = bG[i] / wb;
        const mbb = bB[i] / wb;
        const dr = mfr - mbr;
        const dg = mfg - mbg;
        const db = mfb - mbb;
        const dd = dr * dr + dg * dg + db * db;
        let t = ((R[i] - mbr) * dr + (G[i] - mbg) * dg + (B[i] - mbb) * db) / (dd + 1e-6);
        t = (t - 0.05) / 0.9;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const conf = dd / (dd + KC);
        v = conf * t + (1 - conf) * soft;
      }
      if (d2 > 1.01) {
        // second ring: may soften but never flips side
        if (fg) v = v < 0.5 ? 0.5 : v;
        else v = v > 0.5 ? 0.5 : v;
      }
      a[i] = v;
    }
    // drop stray soft pixels that are not attached to any solid foreground
    for (let i = 0; i < n; i++) {
      if (state[i] === 0) a[i] = 0;
      else if (state[i] === 2) a[i] = 1;
    }
  }

  for (let y = 0; y < h; y++) {
    const oo = (y + y0) * W + x0;
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const v = a[o + x] * 255 + 0.5;
      out[oo + x] = v >= 255 ? 255 : v;
    }
  }
  return { width: W, height: H, data: out };
}

/**
 * Removes foreground specks (components smaller than minArea that contain no sure-fg pixel) and
 * fills pin-holes (background components smaller than minArea that contain no sure-bg pixel and do
 * not touch the window border). In place.
 */
function cleanupSegmentation(seg: Uint8Array, state: Uint8Array, w: number, h: number, minArea: number): void {
  const n = w * h;
  {
    const { labels, areas, count } = labelComponents(seg, w, h, true);
    if (count > 1) {
      const sure = new Uint8Array(count + 1);
      for (let i = 0; i < n; i++) if (state[i] === 2) sure[labels[i]] = 1;
      let largest = 1;
      for (let l = 2; l <= count; l++) if (areas[l] > areas[largest]) largest = l;
      for (let i = 0; i < n; i++) {
        const l = labels[i];
        if (l && l !== largest && !sure[l] && areas[l] < minArea) seg[i] = 0;
      }
    }
  }
  {
    const invSeg = new Uint8Array(n);
    for (let i = 0; i < n; i++) invSeg[i] = 1 - seg[i];
    const { labels, areas, count } = labelComponents(invSeg, w, h, false);
    if (count > 1) {
      const keep = new Uint8Array(count + 1);
      for (let i = 0; i < n; i++) if (state[i] === 0) keep[labels[i]] = 1;
      for (let x = 0; x < w; x++) {
        keep[labels[x]] = 1;
        keep[labels[(h - 1) * w + x]] = 1;
      }
      for (let y = 0; y < h; y++) {
        keep[labels[y * w]] = 1;
        keep[labels[y * w + w - 1]] = 1;
      }
      for (let i = 0; i < n; i++) {
        const l = labels[i];
        if (l && !keep[l] && areas[l] < minArea) seg[i] = 1;
      }
    }
  }
}

/**
 * Foreground colour decontamination. For semi-transparent pixels the observed colour is a mix
 * I = a F + (1-a) B. F is estimated by extrapolating solid foreground colours outward (push-pull),
 * B by extrapolating background inward, then F is refined with the compositing equation where a is
 * large enough to make that stable. Fully transparent pixels near the edge also receive the
 * extrapolated foreground colour (so bilinear texture sampling never pulls in the old background).
 * Returns straight (non-premultiplied) RGBA with alpha applied.
 */
export function decontaminate(rgba: RgbaImage, alpha: GrayImage): RgbaImage {
  const W = rgba.width;
  const H = rgba.height;
  if (alpha.width !== W || alpha.height !== H) throw new Error('decontaminate: alpha size mismatch');
  const out = new Uint8ClampedArray(W * H * 4);
  const ad = alpha.data;
  const src = rgba.data;
  const bounds = maskBounds(alpha, 1);
  if (!bounds) return { width: W, height: H, data: out };
  const PAD = 3;
  const x0 = Math.max(0, bounds.x - PAD);
  const y0 = Math.max(0, bounds.y - PAD);
  const x1 = Math.min(W, bounds.x + bounds.width + PAD);
  const y1 = Math.min(H, bounds.y + bounds.height + PAD);
  const w = x1 - x0;
  const h = y1 - y0;
  const n = w * h;
  const SOLID = 250;
  const CLEAR = 5;
  let soft = false;
  const al = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    const so = (y + y0) * W + x0;
    for (let x = 0; x < w; x++) {
      const v = ad[so + x];
      al[y * w + x] = v;
      if (v > 0 && v < SOLID) soft = true;
    }
  }
  if (!soft) {
    // nothing to unmix: just apply alpha
    for (let y = 0; y < h; y++) {
      const so = (y + y0) * W + x0;
      for (let x = 0; x < w; x++) {
        const v = al[y * w + x];
        if (v === 0) continue;
        const s4 = (so + x) * 4;
        out[s4] = src[s4];
        out[s4 + 1] = src[s4 + 1];
        out[s4 + 2] = src[s4 + 2];
        out[s4 + 3] = v;
      }
    }
    return { width: W, height: H, data: out };
  }
  const fR = new Float32Array(n);
  const fG = new Float32Array(n);
  const fB = new Float32Array(n);
  const fW = new Float32Array(n);
  const bR = new Float32Array(n);
  const bG = new Float32Array(n);
  const bB = new Float32Array(n);
  const bW = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const so = (y + y0) * W + x0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const v = al[i];
      const s4 = (so + x) * 4;
      if (v >= SOLID) {
        // interior solid pixels are fully trusted, the rim of the solid region only a little
        const inner =
          (x === 0 || al[i - 1] >= SOLID) &&
          (x === w - 1 || al[i + 1] >= SOLID) &&
          (y === 0 || al[i - w] >= SOLID) &&
          (y === h - 1 || al[i + w] >= SOLID);
        fW[i] = inner ? 1 : 0.1;
        fR[i] = src[s4];
        fG[i] = src[s4 + 1];
        fB[i] = src[s4 + 2];
      } else if (v <= CLEAR) {
        const inner =
          (x === 0 || al[i - 1] <= CLEAR) &&
          (x === w - 1 || al[i + 1] <= CLEAR) &&
          (y === 0 || al[i - w] <= CLEAR) &&
          (y === h - 1 || al[i + w] <= CLEAR);
        bW[i] = inner ? 1 : 0.1;
        bR[i] = src[s4];
        bG[i] = src[s4 + 1];
        bB[i] = src[s4 + 2];
      }
    }
  }
  pushPull([fR, fG, fB], fW, w, h);
  pushPull([bR, bG, bB], bW, w, h);
  for (let y = 0; y < h; y++) {
    const so = (y + y0) * W + x0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const v = al[i];
      const s4 = (so + x) * 4;
      if (v >= SOLID) {
        out[s4] = src[s4];
        out[s4 + 1] = src[s4 + 1];
        out[s4 + 2] = src[s4 + 2];
        out[s4 + 3] = v;
      } else if (v === 0) {
        out[s4] = fR[i];
        out[s4 + 1] = fG[i];
        out[s4 + 2] = fB[i];
      } else {
        const t = v / 255;
        const it = 1 / t;
        for (let c = 0; c < 3; c++) {
          const fh = c === 0 ? fR[i] : c === 1 ? fG[i] : fB[i];
          const bh = c === 0 ? bR[i] : c === 1 ? bG[i] : bB[i];
          let est = (src[s4 + c] - (1 - t) * bh) * it;
          // keep the unmixed estimate near the extrapolated foreground (limits noise blow-up)
          const lo = fh - 48;
          const hi = fh + 48;
          est = est < lo ? lo : est > hi ? hi : est;
          out[s4 + c] = t * est + (1 - t) * fh;
        }
        out[s4 + 3] = v;
      }
    }
  }
  return { width: W, height: H, data: out };
}

/**
 * refineAlpha + decontaminate + tight crop with `pad` px padding (default 2).
 * `rect` is in source coordinates; `cutout` and `alpha` have rect size.
 * When nothing is selected, rect has zero size.
 */
export function liftObject(
  rgba: RgbaImage,
  coarse: GrayImage,
  opts?: { pad?: number; band?: number },
): { cutout: RgbaImage; alpha: GrayImage; rect: Rect } {
  const full = refineAlpha(rgba, coarse, { band: opts?.band });
  const b = maskBounds(full, 1);
  if (!b) {
    return {
      cutout: { width: 0, height: 0, data: new Uint8ClampedArray(0) },
      alpha: { width: 0, height: 0, data: new Uint8Array(0) },
      rect: { x: 0, y: 0, width: 0, height: 0 },
    };
  }
  const pad = Math.max(0, Math.round(opts?.pad ?? 2));
  const x0 = Math.max(0, b.x - pad);
  const y0 = Math.max(0, b.y - pad);
  const x1 = Math.min(rgba.width, b.x + b.width + pad);
  const y1 = Math.min(rgba.height, b.y + b.height + pad);
  const rect: Rect = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  // decontaminate on a slightly larger crop so background samples exist all around
  const m = 4;
  const ex0 = Math.max(0, x0 - m);
  const ey0 = Math.max(0, y0 - m);
  const ex1 = Math.min(rgba.width, x1 + m);
  const ey1 = Math.min(rgba.height, y1 + m);
  const big: Rect = { x: ex0, y: ey0, width: ex1 - ex0, height: ey1 - ey0 };
  const clean = decontaminate(cropRgba(rgba, big), cropGray(full, big));
  const inner: Rect = { x: x0 - ex0, y: y0 - ey0, width: rect.width, height: rect.height };
  return { cutout: cropRgba(clean, inner), alpha: cropGray(full, rect), rect };
}
