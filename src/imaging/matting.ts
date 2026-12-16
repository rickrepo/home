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
 * Turns a coarse (soft or hard) mask into a near pixel-accurate alpha.
 *
 * 1. Trimap from the coarse mask: sure-fg / sure-bg further than band/2 from its edge, unknown band
 *    in between.
 * 2. In the band, iterate: local Gaussian colour models of foreground and background (windowed,
 *    weighted by the current alpha, so thin parts such as legs contribute their own colours) ->
 *    per-pixel log-likelihood ratio + distance prior from the coarse edge -> contrast-sensitive
 *    mean-field smoothing (GrabCut-like pairwise term: the boundary prefers to sit on image edges and
 *    to be short), which snaps the edge to real image edges.
 * 3. Segmentation clean-up: ragged spikes / notches, specks, pin-holes.
 * 4. Sub-pixel rim: the 1-2 px on either side of the edge are unmixed against clean fg / bg colours
 *    sampled just beyond the edge, giving an anti-aliased alpha without halo.
 *
 * Sure regions are returned exactly 0 / 255. Cost is dominated by a few O(window) passes; the
 * window is the mask's bounding box plus padding, the per-pixel solve only touches the band.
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

  // default band: grows with the object, and is never narrower than what a mask upsampled from a
  // ~256 px network output can be off by (about one low-res pixel on either side)
  let band = opts?.band ?? Math.round(Math.max(Math.sqrt(area) * 0.06, (2.5 * Math.max(W, H)) / 256));
  if (opts?.band === undefined) band = Math.min(40, Math.max(8, band));
  const r = Math.max(1, band / 2);
  const iterations = Math.max(1, Math.round(opts?.iterations ?? 3));
  const Rb = Math.max(2, Math.round(r * 1.5)); // local colour-model radius (box applied twice)
  const pad = Math.ceil(r) + 2 * Rb + 2;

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

  // state: 0 sure bg, 1 unknown, 2 sure fg ; prior logit from the signed distance to the coarse edge
  const state = new Uint8Array(n);
  const prior = new Float32Array(n);
  const a = new Float32Array(n);
  const r2 = r * r;
  const PRIOR_K = 2;
  const INSIDE_BIAS = 1;
  let nBand = 0;
  for (let i = 0; i < n; i++) {
    if (hard[i]) {
      if (dIn[i] > r2) {
        state[i] = 2;
        a[i] = 1;
      } else {
        state[i] = 1;
        const s = Math.sqrt(dIn[i]) - 0.5;
        // inside the coarse mask a constant bonus: cutting into the object (chewed edge) is worse
        // than keeping a pixel of background, so removal needs clear evidence
        prior[i] = (PRIOR_K * s) / r + INSIDE_BIAS;
        a[i] = 0.5 + (0.5 * s) / r;
        nBand++;
      }
    } else if (dOut[i] > r2) {
      state[i] = 0;
    } else {
      state[i] = 1;
      const s = Math.sqrt(dOut[i]) - 0.5;
      prior[i] = (-PRIOR_K * s) / r;
      a[i] = 0.5 - (0.5 * s) / r;
      nBand++;
    }
  }

  if (nBand > 0) {
    const bandIdx = new Int32Array(nBand);
    {
      let k = 0;
      for (let i = 0; i < n; i++) if (state[i] === 1) bandIdx[k++] = i;
    }

    // ---- pairwise terms: 8 neighbours, contrast sensitive ----
    const MF_ITERS = 12;
    const MF_DATA = 0.5;
    const MF_BETA = 6;
    const nb = new Int32Array(nBand * 8);
    const pw = new Float32Array(nBand * 8);
    {
      let mean = 0;
      let cnt = 0;
      for (let k = 0; k < nBand; k++) {
        const i = bandIdx[k];
        const x = i % w;
        const y = (i - x) / w;
        for (let j = 0; j < 8; j++) {
          const dx = j === 0 || j === 4 || j === 6 ? -1 : j === 1 || j === 5 || j === 7 ? 1 : 0;
          const dy = j === 2 || j === 4 || j === 5 ? -1 : j === 3 || j === 6 || j === 7 ? 1 : 0;
          const xx = x + dx;
          const yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) {
            nb[k * 8 + j] = i;
            pw[k * 8 + j] = -1;
            continue;
          }
          const o = yy * w + xx;
          const d = (R[i] - R[o]) * (R[i] - R[o]) + (G[i] - G[o]) * (G[i] - G[o]) + (B[i] - B[o]) * (B[i] - B[o]);
          nb[k * 8 + j] = o;
          pw[k * 8 + j] = d;
          mean += d;
          cnt++;
        }
      }
      mean = mean / Math.max(1, cnt) + 1e-6;
      const kExp = 1 / (2 * mean);
      // total coupling is MF_BETA in a flat neighbourhood; diagonals count 1/sqrt2
      const cs = MF_BETA / (4 + 4 * Math.SQRT1_2);
      for (let k = 0; k < nBand * 8; k++) {
        pw[k] = pw[k] < 0 ? 0 : Math.exp(-pw[k] * kExp) * ((k & 7) < 4 ? cs : cs * Math.SQRT1_2);
      }
    }

    // ---- local colour models, computed on a reduced grid (they are smooth by construction) ----
    const sh = Rb >= 12 ? 2 : Rb >= 6 ? 1 : 0;
    const sc = 1 << sh;
    const cw = (w + sc - 1) >> sh;
    const chh = (h + sc - 1) >> sh;
    const cn = cw * chh;
    const rc = Math.max(1, Math.round(Rb / sc));
    // per side: weight, 3 first moments, 6 second moments (full 3x3 colour covariance, so that
    // shading along one colour direction does not make the model accept off-hue pixels)
    const NP = 20;
    const P: Float32Array[] = [];
    for (let k = 0; k < NP; k++) P.push(new Float32Array(cn));
    const ctmp = new Float32Array(cn);
    const lg = new Float32Array(nBand);
    const V0 = (3 / 255) * (3 / 255);
    const SEP_K = 2;
    const invSc = 1 / sc;
    const m = new Float64Array(NP); // interpolated moments for the current pixel

    // ---- global (whole object) colour histograms from the sure regions ----
    // Local Gaussians are sharp but uni-modal: trims, nail heads, feet etc. look "unlike the local
    // foreground". The global histograms know every colour the object / surroundings contain, so
    // they veto the local model where it would cut such details off (and vice versa).
    const glob = globalLogRatio(R, G, B, state, bandIdx, n);

    for (let it = 0; it < iterations; it++) {
      for (let k = 0; k < NP; k++) P[k].fill(0);
      for (let y = 0; y < h; y++) {
        const o = y * w;
        const co = (y >> sh) * cw;
        for (let x = 0; x < w; x++) {
          const i = o + x;
          const al = a[i];
          let wf = al * al;
          let wb = (1 - al) * (1 - al);
          if (it === 0 && state[i] === 1) {
            // first pass: the band is not trustworthy yet, models come (almost) only from sure regions
            wf *= 0.03;
            wb *= 0.03;
          }
          const ci = co + (x >> sh);
          const pr = R[i];
          const pg = G[i];
          const pb = B[i];
          if (wf > 0) {
            P[0][ci] += wf;
            P[1][ci] += wf * pr;
            P[2][ci] += wf * pg;
            P[3][ci] += wf * pb;
            P[4][ci] += wf * pr * pr;
            P[5][ci] += wf * pr * pg;
            P[6][ci] += wf * pr * pb;
            P[7][ci] += wf * pg * pg;
            P[8][ci] += wf * pg * pb;
            P[9][ci] += wf * pb * pb;
          }
          if (wb > 0) {
            P[10][ci] += wb;
            P[11][ci] += wb * pr;
            P[12][ci] += wb * pg;
            P[13][ci] += wb * pb;
            P[14][ci] += wb * pr * pr;
            P[15][ci] += wb * pr * pg;
            P[16][ci] += wb * pr * pb;
            P[17][ci] += wb * pg * pg;
            P[18][ci] += wb * pg * pb;
            P[19][ci] += wb * pb * pb;
          }
        }
      }
      for (let k = 0; k < NP; k++) {
        boxBlur(P[k], cw, chh, rc, P[k], ctmp);
        boxBlur(P[k], cw, chh, rc, P[k], ctmp);
      }
      for (let k = 0; k < nBand; k++) {
        const i = bandIdx[k];
        const x = i % w;
        const y = (i - x) / w;
        // bilinear lookup in the reduced grid
        const gx = (x + 0.5) * invSc - 0.5;
        const gy = (y + 0.5) * invSc - 0.5;
        let X0 = Math.floor(gx);
        let Y0 = Math.floor(gy);
        let tx = gx - X0;
        let ty = gy - Y0;
        let X1 = X0 + 1;
        let Y1 = Y0 + 1;
        if (X0 < 0) {
          X0 = 0;
          tx = 0;
        }
        if (Y0 < 0) {
          Y0 = 0;
          ty = 0;
        }
        if (X1 > cw - 1) X1 = cw - 1;
        if (Y1 > chh - 1) Y1 = chh - 1;
        const i00 = Y0 * cw + X0;
        const i01 = Y0 * cw + X1;
        const i10 = Y1 * cw + X0;
        const i11 = Y1 * cw + X1;
        const w00 = (1 - tx) * (1 - ty);
        const w01 = tx * (1 - ty);
        const w10 = (1 - tx) * ty;
        const w11 = tx * ty;
        for (let q = 0; q < NP; q++) {
          const p = P[q];
          m[q] = p[i00] * w00 + p[i01] * w01 + p[i10] * w10 + p[i11] * w11;
        }
        let logit = prior[i];
        const wf = m[0];
        const wb = m[10];
        if (wf > 1e-5 && wb > 1e-5) {
          const pr = R[i];
          const pg = G[i];
          const pb = B[i];
          let llr = 0;
          let sep = 0;
          let mur = 0;
          let mug = 0;
          let mub = 0;
          // side 0 = foreground, side 1 = background
          for (let side = 0; side < 2; side++) {
            const o = side * 10;
            const kw = 1 / m[o];
            const mr = m[o + 1] * kw;
            const mg = m[o + 2] * kw;
            const mb = m[o + 3] * kw;
            // covariance + noise floor
            const c0 = m[o + 4] * kw - mr * mr + V0;
            const c1 = m[o + 5] * kw - mr * mg;
            const c2 = m[o + 6] * kw - mr * mb;
            const c3 = m[o + 7] * kw - mg * mg + V0;
            const c4 = m[o + 8] * kw - mg * mb;
            const c5 = m[o + 9] * kw - mb * mb + V0;
            const A0 = c3 * c5 - c4 * c4;
            const A1 = c2 * c4 - c1 * c5;
            const A2 = c1 * c4 - c2 * c3;
            let det = c0 * A0 + c1 * A1 + c2 * A2;
            if (det < 1e-15) det = 1e-15;
            const id = 1 / det;
            const A3 = c0 * c5 - c2 * c2;
            const A4 = c1 * c2 - c0 * c4;
            const A5 = c0 * c3 - c1 * c1;
            const dr = pr - mr;
            const dg = pg - mg;
            const db = pb - mb;
            const maha =
              (dr * (A0 * dr + A1 * dg + A2 * db) + dg * (A1 * dr + A3 * dg + A4 * db) + db * (A2 * dr + A4 * dg + A5 * db)) * id;
            const e = 0.5 * maha + 0.5 * Math.log(det);
            if (side === 0) {
              llr -= e;
              mur = mr;
              mug = mg;
              mub = mb;
            } else {
              llr += e;
              mur -= mr;
              mug -= mg;
              mub -= mb;
            }
            if (side === 1) {
              // separation of the two means measured in the background's metric ...
              sep +=
                (mur * (A0 * mur + A1 * mug + A2 * mub) + mug * (A1 * mur + A3 * mug + A4 * mub) + mub * (A2 * mur + A4 * mug + A5 * mub)) * id;
            } else {
              // ... (foreground metric is added below once the difference is known)
              m[0] = A0 * id;
              m[1] = A1 * id;
              m[2] = A2 * id;
              m[3] = A3 * id;
              m[4] = A4 * id;
              m[5] = A5 * id;
            }
          }
          sep +=
            mur * (m[0] * mur + m[1] * mug + m[2] * mub) + mug * (m[1] * mur + m[3] * mug + m[4] * mub) + mub * (m[2] * mur + m[4] * mug + m[5] * mub);
          sep *= 0.25;
          if (llr > 8) llr = 8;
          else if (llr < -8) llr = -8;
          if (glob) {
            const g = glob[k];
            // the two experts must agree for a confident decision; the more cautious one sets the strength
            if (llr * g < 0) llr = 0.25 * (llr + g);
            else if (Math.abs(g) < Math.abs(llr)) llr = 0.5 * (llr + g);
          }
          // when the two local models overlap the likelihood ratio is mostly noise: trust the prior
          logit += (llr * sep) / (sep + SEP_K);
        } else if (wf <= 1e-5 && wb > 1e-5) logit -= 4;
        else if (wb <= 1e-5 && wf > 1e-5) logit += 4;
        lg[k] = MF_DATA * logit;
        a[i] = 1 / (1 + Math.exp(-logit));
      }
      // mean-field updates (Gauss-Seidel, alternating sweep direction)
      for (let mf = 0; mf < MF_ITERS; mf++) {
        const fwd = mf % 2 === 0;
        for (let kk = 0; kk < nBand; kk++) {
          const k = fwd ? kk : nBand - 1 - kk;
          const q = k * 8;
          const z =
            lg[k] +
            pw[q] * (2 * a[nb[q]] - 1) +
            pw[q + 1] * (2 * a[nb[q + 1]] - 1) +
            pw[q + 2] * (2 * a[nb[q + 2]] - 1) +
            pw[q + 3] * (2 * a[nb[q + 3]] - 1) +
            pw[q + 4] * (2 * a[nb[q + 4]] - 1) +
            pw[q + 5] * (2 * a[nb[q + 5]] - 1) +
            pw[q + 6] * (2 * a[nb[q + 6]] - 1) +
            pw[q + 7] * (2 * a[nb[q + 7]] - 1);
          a[bandIdx[k]] = 1 / (1 + Math.exp(-z));
        }
      }
    }

    // ---- hard segmentation + clean-up ----
    const seg = new Uint8Array(n);
    for (let i = 0; i < n; i++) seg[i] = a[i] >= 0.5 ? 1 : 0;
    const minArea = Math.max(12, Math.round(area * 0.0015));
    despike(seg, dIn, dOut, state, w, h, Math.min(3.2, Math.max(1.5, r / 2.5)));
    cleanupSegmentation(seg, state, w, h, minArea);

    // ---- sub-pixel rim ----
    // cls: 1 = touches the other side through a 4-neighbour, 2 = only diagonally, 0 = not on the rim
    const cls = new Uint8Array(n);
    for (let k = 0; k < nBand; k++) {
      const i = bandIdx[k];
      const x = i % w;
      const y = (i - x) / w;
      const s = seg[i];
      const l = x > 0;
      const rr = x < w - 1;
      const u = y > 0;
      const d = y < h - 1;
      if ((l && seg[i - 1] !== s) || (rr && seg[i + 1] !== s) || (u && seg[i - w] !== s) || (d && seg[i + w] !== s)) {
        cls[i] = 1;
      } else if (
        (l && u && seg[i - w - 1] !== s) ||
        (rr && u && seg[i - w + 1] !== s) ||
        (l && d && seg[i + w - 1] !== s) ||
        (rr && d && seg[i + w + 1] !== s)
      ) {
        cls[i] = 2;
      }
    }
    const KC = 3 * (12 / 255) * (12 / 255);
    const RW = 4;
    for (let k = 0; k < nBand; k++) {
      const i = bandIdx[k];
      const c = cls[i];
      if (c === 0) {
        a[i] = seg[i];
        continue;
      }
      const x = i % w;
      const y = (i - x) / w;
      const xa = x - RW < 0 ? 0 : x - RW;
      const xb = x + RW > w - 1 ? w - 1 : x + RW;
      const ya = y - RW < 0 ? 0 : y - RW;
      const yb = y + RW > h - 1 ? h - 1 : y + RW;
      let wf = 0;
      let sfr = 0;
      let sfg = 0;
      let sfb = 0;
      let wb = 0;
      let sbr = 0;
      let sbg = 0;
      let sbb = 0;
      let near = 0;
      let nearCnt = 0;
      for (let yy = ya; yy <= yb; yy++) {
        const o = yy * w;
        const ay = yy - y;
        for (let xx = xa; xx <= xb; xx++) {
          const j = o + xx;
          const ax = xx - x;
          // clean samples (not on the rim themselves) dominate; rim pixels are a weak fallback
          const wt = cls[j] ? 0.02 : 1;
          const close = ax >= -1 && ax <= 1 && ay >= -1 && ay <= 1;
          if (seg[j]) {
            wf += wt;
            sfr += wt * R[j];
            sfg += wt * G[j];
            sfb += wt * B[j];
            if (close) near++;
          } else {
            wb += wt;
            sbr += wt * R[j];
            sbg += wt * G[j];
            sbb += wt * B[j];
          }
          if (close) nearCnt++;
        }
      }
      const soft = near / nearCnt;
      let v = soft;
      if (wf > 0 && wb > 0) {
        const mbr = sbr / wb;
        const mbg = sbg / wb;
        const mbb = sbb / wb;
        const dr = sfr / wf - mbr;
        const dg = sfg / wf - mbg;
        const db = sfb / wf - mbb;
        const dd = dr * dr + dg * dg + db * db;
        let t = ((R[i] - mbr) * dr + (G[i] - mbg) * dg + (B[i] - mbb) * db) / (dd + 1e-6);
        t = (t - 0.05) / 0.9;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const conf = dd / (dd + KC);
        v = conf * t + (1 - conf) * soft;
      }
      if (c === 2) {
        // second ring: may soften but never flips side
        if (seg[i]) v = v < 0.5 ? 0.5 : v;
        else v = v > 0.5 ? 0.5 : v;
      }
      a[i] = v;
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
 * log p(colour | sure-fg) / p(colour | sure-bg) for every band pixel from smoothed 32^3 colour
 * histograms; null when either sure region is too small to be meaningful.
 */
function globalLogRatio(
  R: Float32Array,
  G: Float32Array,
  B: Float32Array,
  state: Uint8Array,
  bandIdx: Int32Array,
  n: number,
): Float32Array | null {
  const Q = 32;
  const NB = Q * Q * Q;
  let hf: Float32Array = new Float32Array(NB);
  let hb: Float32Array = new Float32Array(NB);
  let nf = 0;
  let nbk = 0;
  const qs = Q - 0.001;
  for (let i = 0; i < n; i++) {
    const st = state[i];
    if (st === 1) continue;
    const bin = (((R[i] * qs) | 0) * Q + ((G[i] * qs) | 0)) * Q + ((B[i] * qs) | 0);
    if (st === 2) {
      hf[bin]++;
      nf++;
    } else {
      hb[bin]++;
      nbk++;
    }
  }
  if (nf < 64 || nbk < 64) return null;
  // separable [1 2 1] smoothing along the three colour axes
  const smooth = (src: Float32Array): Float32Array => {
    let a = src;
    for (const step of [1, Q, Q * Q]) {
      const o = new Float32Array(NB);
      for (let i = 0; i < NB; i++) {
        const c = Math.floor(i / step) % Q;
        const lo = c > 0 ? a[i - step] : a[i];
        const hi = c < Q - 1 ? a[i + step] : a[i];
        o[i] = 0.25 * lo + 0.5 * a[i] + 0.25 * hi;
      }
      a = o;
    }
    return a;
  };
  hf = smooth(hf);
  hb = smooth(hb);
  const out = new Float32Array(bandIdx.length);
  const eps = 0.05 / NB;
  const kf = 1 / nf;
  const kb = 1 / nbk;
  for (let k = 0; k < bandIdx.length; k++) {
    const i = bandIdx[k];
    const bin = (((R[i] * qs) | 0) * Q + ((G[i] * qs) | 0)) * Q + ((B[i] * qs) | 0);
    let v = Math.log((hf[bin] * kf + eps) / (hb[bin] * kb + eps));
    if (v > 6) v = 6;
    else if (v < -6) v = -6;
    out[k] = v;
  }
  return out;
}

/**
 * Removes thin ragged protrusions (morphological opening, radius rho) and fills 1-2 px notches
 * (closing) of the segmentation, except where the coarse mask itself is thin (legs, slats, gaps
 * between them), so genuine thin structures survive. dIn / dOut are the squared distance
 * transforms of the coarse mask (inside / outside). In place.
 */
function despike(
  seg: Uint8Array,
  dIn: Float32Array,
  dOut: Float32Array,
  state: Uint8Array,
  w: number,
  h: number,
  rho: number,
): void {
  const n = w * h;
  const r2 = rho * rho;
  const t = new Uint8Array(n);
  // thick parts of the coarse fg / bg = pixels within reach of its erosion by rp
  const rp2 = (rho + 1.5) * (rho + 1.5);
  const rq2 = (rho + 3.5) * (rho + 3.5);
  for (let i = 0; i < n; i++) t[i] = dIn[i] > rp2 ? 1 : 0;
  const nearThickFg = edtSq(t, w, h);
  for (let i = 0; i < n; i++) t[i] = dOut[i] > rp2 ? 1 : 0;
  const nearThickBg = edtSq(t, w, h);
  // opening
  for (let i = 0; i < n; i++) t[i] = 1 - seg[i];
  let d = edtSq(t, w, h);
  for (let i = 0; i < n; i++) t[i] = d[i] > r2 ? 1 : 0; // eroded
  const dOpen = edtSq(t, w, h);
  // closing (small radius: only pixel-scale notches)
  const c2 = Math.min(r2, 1.1 * 1.1);
  d = edtSq(seg, w, h);
  for (let i = 0; i < n; i++) t[i] = d[i] <= c2 ? 0 : 1; // complement of dilated
  d = edtSq(t, w, h);
  for (let i = 0; i < n; i++) {
    if (state[i] !== 1) continue;
    if (seg[i]) {
      // drop pixels the opening removes, unless they belong to a thin part of the coarse mask
      const thinFg = dIn[i] > 0 && nearThickFg[i] > rq2;
      if (dOpen[i] > r2 && !thinFg) seg[i] = 0;
    } else {
      const thinBg = dOut[i] > 0 && nearThickBg[i] > rq2;
      if (d[i] > c2 && !thinBg) seg[i] = 1;
    }
  }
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
