import type { RgbaImage, GrayImage, FloatImage } from '../core/types';
import { boxBlur, edtSq, makeRng, pushPull } from './util';

export interface InpaintOptions {
  /** Patch side in px at the solve resolution (odd, default 7). */
  patchSize?: number;
  /** EM (search + vote) iterations at the finest fully-solved level (default 4; coarser levels get more). */
  iterations?: number;
  /**
   * Optional per-pixel label map (same size as the image). A hole pixel only copies from source
   * pixels with the same label (e.g. 0 = floor, 1 = wall). Labels inside the hole say what the
   * hole *should* become. If a label has no usable source pixels the constraint is dropped for it.
   */
  guide?: Uint8Array;
  /**
   * Largest side (px) of the working region that gets the full PatchMatch treatment (default 512).
   * Finer pyramid levels above it are only refined lightly (NNF upsampling + a short local search),
   * which re-synthesises full-resolution detail from real source patches at little cost.
   */
  maxSize?: number;
}

/**
 * Channels per pixel in the working images: R, G, B plus a texture-energy channel E (scaled local
 * luma standard deviation). E takes part in patch matching and is voted like a colour. Without it
 * SSD + averaging has a well known bias: a slightly blurry estimate matches flat sources (walls,
 * leather) better than the correct textured ones (carpet, wood grain) and the fill collapses into
 * smooth blobs. With E, "textured" stays textured even when the colour estimate is still soft.
 */
const C = 4;
/** weight of the texture-energy channel relative to colour (applied when the channel is built) */
const E_GAIN = 2.5;
/** proximity prior: a source a full region-width away costs like this RMS colour error per channel */
const PROX_RMS = 10;
/**
 * Vertical offsets cost this much more than horizontal ones: in a room photo the same image row
 * is roughly the same distance from the camera, i.e. the same texture scale, focus and lighting
 * falloff on the floor, so sideways sources are far more likely to fit than ones further up / down.
 */
const PROX_ROW = 3;
/** random-search candidates must beat the current match by this factor (favours coherent fields) */
const COHERENCE = 0.8;
/** seam correction: blur radius of the rim difference and its decay length into the hole (px) */
const SEAM_BLUR = 6;
const SEAM_FADE = 24;
/** robust vote: 1 / (2 sigma^2) with sigma = 18 levels (sum over RGB) */
const ROBUST_K = 1 / (2 * 18 * 18 * 3);
const ROBUST_K_FINAL = 1 / (2 * 4 * 4 * 3);

interface Level {
  w: number;
  h: number;
  /** interleaved R,G,B,E float */
  img: Float32Array;
  hole: Uint8Array;
  guide: Uint8Array | null;
}

/** Fills channel E of the known pixels with E_GAIN * local luma std-dev (5x5, known pixels only). */
function computeEnergy(l: Level): void {
  const { w, h, img, hole } = l;
  const n = w * h;
  const k = new Float32Array(n);
  const m1 = new Float32Array(n);
  const m2 = new Float32Array(n);
  const tmp = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (hole[i]) continue;
    const y = 0.299 * img[i * C] + 0.587 * img[i * C + 1] + 0.114 * img[i * C + 2];
    k[i] = 1;
    m1[i] = y;
    m2[i] = y * y;
  }
  boxBlur(k, w, h, 2, k, tmp);
  boxBlur(m1, w, h, 2, m1, tmp);
  boxBlur(m2, w, h, 2, m2, tmp);
  for (let i = 0; i < n; i++) {
    if (hole[i] || k[i] <= 1e-6) {
      img[i * C + 3] = 0;
      continue;
    }
    const mu = m1[i] / k[i];
    const v = m2[i] / k[i] - mu * mu;
    img[i * C + 3] = E_GAIN * Math.sqrt(v > 0 ? v : 0);
  }
}

function downLevel(l: Level): Level {
  const { w, h, img, hole, guide } = l;
  const W = (w + 1) >> 1;
  const H = (h + 1) >> 1;
  const oimg = new Float32Array(W * H * C);
  const ohole = new Uint8Array(W * H);
  const oguide = guide ? new Uint8Array(W * H) : null;
  for (let Y = 0; Y < H; Y++) {
    const y0 = Y * 2;
    const y1 = y0 + 1 < h ? y0 + 1 : y0;
    for (let X = 0; X < W; X++) {
      const x0 = X * 2;
      const x1 = x0 + 1 < w ? x0 + 1 : x0;
      const i0 = y0 * w + x0;
      const i1 = y0 * w + x1;
      const i2 = y1 * w + x0;
      const i3 = y1 * w + x1;
      const k0 = 1 - hole[i0];
      const k1 = 1 - hole[i1];
      const k2 = 1 - hole[i2];
      const k3 = 1 - hole[i3];
      const s = k0 + k1 + k2 + k3;
      const I = Y * W + X;
      if (s < 4) ohole[I] = 1;
      if (s > 0) {
        const inv = 1 / s;
        // E is averaged down too (not recomputed): fine-scale texture energy stays visible at the
        // coarse levels where the global layout is decided and carpet would otherwise look as flat as leather
        for (let c = 0; c < C; c++) {
          oimg[I * C + c] =
            (img[i0 * C + c] * k0 + img[i1 * C + c] * k1 + img[i2 * C + c] * k2 + img[i3 * C + c] * k3) * inv;
        }
      }
      if (oguide && guide) {
        // prefer the label of a known pixel, else top-left
        oguide[I] = k0 ? guide[i0] : k1 ? guide[i1] : k2 ? guide[i2] : k3 ? guide[i3] : guide[i0];
      }
    }
  }
  return { w: W, h: H, img: oimg, hole: ohole, guide: oguide };
}

/** Fill hole pixels of `fine` by bilinear upsampling of `coarse` (already complete). */
function upsampleInto(fine: Level, coarse: Level): void {
  const { w, h, img, hole } = fine;
  const W = coarse.w;
  const H = coarse.h;
  const cimg = coarse.img;
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) * 0.5 - 0.5;
    let Y0 = Math.floor(fy);
    const ty = fy - Y0;
    let Y1 = Y0 + 1;
    if (Y0 < 0) Y0 = 0;
    if (Y1 > H - 1) Y1 = H - 1;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!hole[i]) continue;
      const fx = (x + 0.5) * 0.5 - 0.5;
      let X0 = Math.floor(fx);
      const tx = fx - X0;
      let X1 = X0 + 1;
      if (X0 < 0) X0 = 0;
      if (X1 > W - 1) X1 = W - 1;
      const a = (Y0 * W + X0) * C;
      const b = (Y0 * W + X1) * C;
      const c = (Y1 * W + X0) * C;
      const d = (Y1 * W + X1) * C;
      for (let k = 0; k < C; k++) {
        img[i * C + k] =
          (cimg[a + k] * (1 - tx) + cimg[b + k] * tx) * (1 - ty) + (cimg[c + k] * (1 - tx) + cimg[d + k] * tx) * ty;
      }
    }
  }
}

/**
 * Onion-peel initialisation of the coarsest level: hole pixels are filled from the rim inwards,
 * each copying the centre of the best matching source patch, where the match only looks at the
 * pixels that are already known / filled (masked SSD, exhaustive search over a capped candidate
 * set). This gives PatchMatch a textured, structure-continuing start; starting from a smooth
 * diffusion fill alone makes it lock onto flat sources (walls, leather) and produce blur blobs.
 */
function onionPeel(lv: Level, patch: number, rng: () => number): void {
  const { w, h, img, hole, guide } = lv;
  const n = w * h;
  const half = patch >> 1;
  if (w < patch || h < patch) return;
  const hf = new Float32Array(n);
  for (let i = 0; i < n; i++) hf[i] = hole[i];
  boxBlur(hf, w, h, half, hf);
  const srcAll: number[] = [];
  for (let y = half; y < h - half; y++) {
    for (let x = half; x < w - half; x++) if (hf[y * w + x] <= 1e-6) srcAll.push(y * w + x);
  }
  if (srcAll.length === 0) return;
  const inv = new Uint8Array(n);
  let nHole = 0;
  for (let i = 0; i < n; i++) {
    inv[i] = 1 - hole[i];
    nHole += hole[i];
  }
  if (nHole === 0) return;
  const d = edtSq(inv, w, h);
  const order = new Int32Array(nHole);
  {
    let k = 0;
    for (let i = 0; i < n; i++) if (hole[i]) order[k++] = i;
  }
  // Peel order: distance to the rim, except that the part of the rim *below* the hole advances
  // twice as fast. What lies under a removed object is its support surface (floor, table top) and
  // that is what most plausibly continues behind it, rather than a neighbouring sofa or the wall.
  const key = new Float32Array(n);
  for (let x = 0; x < w; x++) {
    let below = Infinity; // vertical distance to the nearest known pixel underneath
    for (let y = h - 1; y >= 0; y--) {
      const i = y * w + x;
      if (!hole[i]) {
        below = 0;
        continue;
      }
      below += 1;
      const dr = Math.sqrt(d[i]);
      key[i] = Math.min(dr, 0.5 * below);
    }
  }
  order.sort((p, q) => key[p] - key[q] || p - q);
  // cap the work: ~4M patch comparisons
  const maxCand = Math.max(200, Math.floor(4e6 / nHole));
  const filled = new Uint8Array(inv);
  const offs = new Int32Array(patch * patch);
  for (let k = 0; k < nHole; k++) {
    const p = order[k];
    const px = p % w;
    const py = (p - px) / w;
    const lab = guide ? guide[p] : 0;
    // offsets of the patch pixels that are available on the target side
    let no = 0;
    for (let dy = -half; dy <= half; dy++) {
      const yy = py + dy;
      if (yy < 0 || yy >= h) continue;
      for (let dx = -half; dx <= half; dx++) {
        const xx = px + dx;
        if (xx < 0 || xx >= w) continue;
        if (filled[yy * w + xx] && (!guide || guide[yy * w + xx] === lab)) offs[no++] = dy * w + dx;
      }
    }
    if (no === 0) continue; // keeps the diffusion seed
    let best = Infinity;
    let bq = -1;
    const total = srcAll.length;
    const stride = total > maxCand ? total / maxCand : 1;
    const jitter = stride > 1 ? (rng() % 1024) / 1024 : 0;
    for (let pass = 0; pass < 2 && bq < 0; pass++) {
      // pass 0 honours the guide labels, pass 1 (only if nothing matched) ignores them
      for (let f = jitter * stride; f < total; f += stride) {
        const q = srcAll[f | 0];
        if (pass === 0 && guide && guide[q] !== lab) continue;
        let dd = 0;
        for (let o = 0; o < no; o++) {
          const a = (p + offs[o]) * C;
          const b = (q + offs[o]) * C;
          const d0 = img[a] - img[b];
          const d1 = img[a + 1] - img[b + 1];
          const d2 = img[a + 2] - img[b + 2];
          const d3 = img[a + 3] - img[b + 3];
          dd += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
          if (dd >= best) break;
        }
        if (dd < best) {
          best = dd;
          bq = q;
        }
      }
    }
    if (bq >= 0) {
      img[p * C] = img[bq * C];
      img[p * C + 1] = img[bq * C + 1];
      img[p * C + 2] = img[bq * C + 2];
      img[p * C + 3] = img[bq * C + 3];
    }
    filled[p] = 1;
  }
}

interface SolveResult {
  nnf: Int32Array;
  /**
   * Plain (non-robust) vote of the last iteration for every pixel touched by a target patch:
   * interleaved RGB mean and a coverage flag. On known pixels next to the hole it tells what the
   * synthesis "thinks" they look like, which drives the seam correction.
   */
  mean: Float32Array;
  covered: Uint8Array;
}

/**
 * PatchMatch + voting at one pyramid level. Returns null when the level has no usable
 * targets / sources (then the hole keeps whatever initial colours it has).
 */
function solveLevel(
  lv: Level,
  prev: { nnf: Int32Array; w: number; h: number } | null,
  patch: number,
  emIters: number,
  light: boolean,
  final: boolean,
  rng: () => number,
): SolveResult | null {
  const { w, h, img, hole, guide } = lv;
  const n = w * h;
  const half = patch >> 1;
  if (w < patch || h < patch) return null;

  // pixels whose patch touches the hole
  const hf = new Float32Array(n);
  for (let i = 0; i < n; i++) hf[i] = hole[i];
  boxBlur(hf, w, h, half, hf);
  const valid = new Uint8Array(n);
  let nTargets = 0;
  let nValid = 0;
  const labelCount = new Int32Array(256);
  for (let y = half; y < h - half; y++) {
    for (let x = half; x < w - half; x++) {
      const i = y * w + x;
      if (hf[i] > 1e-6) nTargets++;
      else {
        valid[i] = 1;
        nValid++;
        labelCount[guide ? guide[i] : 0]++;
      }
    }
  }
  if (nTargets === 0 || nValid === 0) return null;
  const targets = new Int32Array(nTargets);
  const srcList = new Int32Array(nValid);
  const labelStart = new Int32Array(257);
  for (let l = 0; l < 256; l++) labelStart[l + 1] = labelStart[l] + labelCount[l];
  {
    const fillPos = labelStart.slice(0, 256);
    let t = 0;
    for (let y = half; y < h - half; y++) {
      for (let x = half; x < w - half; x++) {
        const i = y * w + x;
        if (valid[i]) srcList[fillPos[guide ? guide[i] : 0]++] = i;
        else targets[t++] = i;
      }
    }
  }
  const randSrc = (label: number): number => {
    const c = labelCount[label];
    if (c > 0) return srcList[labelStart[label] + (rng() % c)];
    return srcList[rng() % nValid];
  };

  const rowLen = patch * C;
  // proximity prior (see PROX_RMS): linear in the source-target distance
  const proxK = (PROX_RMS * PROX_RMS * patch * patch * 3) / Math.max(w, h);
  const pdistPlain = (ti: number, si: number, best: number): number => {
    const tx = ti % w;
    const sx = si % w;
    const ddx = tx - sx;
    const ddy = (ti - tx - (si - sx)) / w;
    let d = proxK * Math.sqrt(ddx * ddx + PROX_ROW * PROX_ROW * ddy * ddy);
    if (d >= best) return d;
    let a = (ti - half * w - half) * C;
    let b = (si - half * w - half) * C;
    const step = w * C;
    for (let r = 0; r < patch; r++) {
      for (let k = 0; k < rowLen; k++) {
        const df = img[a + k] - img[b + k];
        d += df * df;
      }
      if (d >= best) return d;
      a += step;
      b += step;
    }
    return d;
  };
  // guided variant: only target pixels carrying the same label as the patch centre are compared,
  // so context from the other side of a label boundary (e.g. carpet next to a wall strip) cannot
  // pull in look-alike sources of the wrong kind
  const pdistGuided = (ti: number, si: number, best: number): number => {
    const g = guide!;
    const lab = g[ti];
    const tx = ti % w;
    const sx = si % w;
    const ddx = tx - sx;
    const ddy = (ti - tx - (si - sx)) / w;
    let d = proxK * Math.sqrt(ddx * ddx + PROX_ROW * PROX_ROW * ddy * ddy);
    if (d >= best) return d;
    let a = ti - half * w - half;
    let b = (si - half * w - half) * C;
    for (let r = 0; r < patch; r++) {
      for (let c = 0; c < patch; c++) {
        if (g[a + c] !== lab) continue;
        const p = (a + c) * C;
        const q = b + c * C;
        const d0 = img[p] - img[q];
        const d1 = img[p + 1] - img[q + 1];
        const d2 = img[p + 2] - img[q + 2];
        const d3 = img[p + 3] - img[q + 3];
        d += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      }
      if (d >= best) return d;
      a += w;
      b += w * C;
    }
    return d;
  };
  const pdist = guide ? pdistGuided : pdistPlain;

  const nnf = new Int32Array(n).fill(-1);
  const dist = new Float32Array(n);
  const acc = new Float32Array(n * C);
  const wsum = new Float32Array(n);

  // ---- initialise the field ----
  for (let t = 0; t < nTargets; t++) {
    const ti = targets[t];
    const lab = guide ? guide[ti] : 0;
    let s = -1;
    if (prev) {
      const x = ti % w;
      const y = (ti - x) / w;
      const cx = Math.min(prev.w - 1, x >> 1);
      const cy = Math.min(prev.h - 1, y >> 1);
      const ps = prev.nnf[cy * prev.w + cx];
      if (ps >= 0) {
        const psx = ps % prev.w;
        const psy = (ps - psx) / prev.w;
        let sx = psx * 2 + (x & 1);
        let sy = psy * 2 + (y & 1);
        sx = sx < half ? half : sx > w - half - 1 ? w - half - 1 : sx;
        sy = sy < half ? half : sy > h - half - 1 ? h - half - 1 : sy;
        let c = sy * w + sx;
        if (!(valid[c] && (!guide || guide[c] === lab || labelCount[lab] === 0))) {
          // look for a valid neighbour close by
          c = -1;
          for (let tries = 0; tries < 8 && c < 0; tries++) {
            let qx = sx + ((rng() % 7) - 3);
            let qy = sy + ((rng() % 7) - 3);
            qx = qx < half ? half : qx > w - half - 1 ? w - half - 1 : qx;
            qy = qy < half ? half : qy > h - half - 1 ? h - half - 1 : qy;
            const q = qy * w + qx;
            if (valid[q] && (!guide || guide[q] === lab || labelCount[lab] === 0)) c = q;
          }
        }
        s = c;
      }
    }
    if (s < 0) s = randSrc(lab);
    nnf[ti] = s;
  }

  let ref: Float32Array | null = null;
  const mean = new Float32Array(n * 3);
  const covered = new Uint8Array(n);
  /**
   * Patch voting. useDist: weight patches by match quality. robust: a second pass re-weights every
   * contribution by its agreement with a reference colour — the colour the pixel's own best match
   * proposes — so overlapping patches that agree are averaged (denoised) while disagreeing ones
   * are ignored instead of being blended into mush. Keeps synthesised texture crisp.
   */
  const vote = (useDist: boolean, robust: boolean, robustK = ROBUST_K): void => {
    let k = 0;
    if (useDist) {
      let md = 0;
      for (let t = 0; t < nTargets; t++) md += dist[targets[t]];
      md /= nTargets;
      // weights fall off for patches that match worse than typical
      k = 1 / Math.max(md * 0.6, patch * patch * C * 16);
    }
    const passes = robust ? 2 : 1;
    for (let pass = 0; pass < passes; pass++) {
      if (pass === 1) {
        if (!ref) ref = new Float32Array(n * C);
        for (let i = 0; i < n; i++) {
          if (wsum[i] <= 0) continue;
          const iv = 1 / wsum[i];
          mean[i * 3] = acc[i * C] * iv;
          mean[i * 3 + 1] = acc[i * C + 1] * iv;
          mean[i * 3 + 2] = acc[i * C + 2] * iv;
          covered[i] = 1;
          // reference = what this pixel's own best match says (hole) / its true colour (known rim);
          // fall back to the plain mean where a hole pixel has no match of its own (image border)
          const s = hole[i] ? nnf[i] : i;
          if (s >= 0) {
            ref[i * C] = img[s * C];
            ref[i * C + 1] = img[s * C + 1];
            ref[i * C + 2] = img[s * C + 2];
          } else {
            const inv = 1 / wsum[i];
            ref[i * C] = acc[i * C] * inv;
            ref[i * C + 1] = acc[i * C + 1] * inv;
            ref[i * C + 2] = acc[i * C + 2] * inv;
          }
        }
      }
      acc.fill(0);
      wsum.fill(0);
      const rf = pass === 1 ? ref : null;
      const strict = robustK === ROBUST_K_FINAL;
      for (let t = 0; t < nTargets; t++) {
        const ti = targets[t];
        const si = nnf[ti];
        const wt = useDist ? Math.exp(-dist[ti] * k) + 1e-4 : 1;
        const lab = guide ? guide[ti] : 0;
        let a = ti - half * w - half;
        let b = (si - half * w - half) * C;
        for (let r = 0; r < patch; r++) {
          for (let c = 0; c < patch; c++) {
            if (guide && guide[a + c] !== lab) continue;
            const p = (a + c) * C;
            const q = b + c * C;
            let wv = wt;
            if (rf) {
              const d0 = img[q] - rf[p];
              const d1 = img[q + 1] - rf[p + 1];
              const d2 = img[q + 2] - rf[p + 2];
              // in the output vote match quality is ignored: only agreement with the pixel's own
              // match counts (otherwise a few well matched neighbours out-vote it and the texture
              // gets averaged away again)
              wv = (strict ? 1 : wt) * (Math.exp(-(d0 * d0 + d1 * d1 + d2 * d2) * robustK) + 1e-7);
            }
            acc[p] += img[q] * wv;
            acc[p + 1] += img[q + 1] * wv;
            acc[p + 2] += img[q + 2] * wv;
            acc[p + 3] += img[q + 3] * wv;
            wsum[a + c] += wv;
          }
          a += w;
          b += w * C;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      if (hole[i] && wsum[i] > 0) {
        const inv = 1 / wsum[i];
        img[i * C] = acc[i * C] * inv;
        img[i * C + 1] = acc[i * C + 1] * inv;
        img[i * C + 2] = acc[i * C + 2] * inv;
        img[i * C + 3] = acc[i * C + 3] * inv;
      }
    }
  };

  if (prev) vote(false, false);

  const maxR = light ? 4 : Math.max(w, h);
  const xmax = w - half - 1;
  const ymax = h - half - 1;
  for (let it = 0; it < emIters; it++) {
    for (let t = 0; t < nTargets; t++) {
      const ti = targets[t];
      dist[ti] = pdist(ti, nnf[ti], Infinity);
    }
    // one scan per EM iteration (alternating direction) is enough once a level starts from an
    // upsampled field; the coarsest level, which starts from scratch, gets both scans
    const passes = prev ? 1 : 2;
    for (let pass = 0; pass < passes; pass++) {
      const fwd = (it + pass) % 2 === 0;
      const dx = fwd ? -1 : 1;
      const dy = fwd ? -w : w;
      for (let tt = 0; tt < nTargets; tt++) {
        const ti = targets[fwd ? tt : nTargets - 1 - tt];
        let best = dist[ti];
        let bs = nnf[ti];
        const lab = guide ? guide[ti] : 0;
        const free = !guide || labelCount[lab] === 0;
        // propagation
        let nb = nnf[ti + dx];
        if (nb >= 0) {
          const c = nb - dx;
          if (c !== bs && valid[c] && (free || guide![c] === lab)) {
            const d = pdist(ti, c, best);
            if (d < best) {
              best = d;
              bs = c;
            }
          }
        }
        nb = nnf[ti + dy];
        if (nb >= 0) {
          const c = nb - dy;
          if (c !== bs && c >= 0 && c < n && valid[c] && (free || guide![c] === lab)) {
            const d = pdist(ti, c, best);
            if (d < best) {
              best = d;
              bs = c;
            }
          }
        }
        // random search around the current best
        let bx = bs % w;
        let by = (bs - bx) / w;
        for (let R = maxR; R >= 1; R >>= 1) {
          let cx = bx + ((rng() % (2 * R + 1)) - R);
          let cy = by + ((rng() % (2 * R + 1)) - R);
          cx = cx < half ? half : cx > xmax ? xmax : cx;
          cy = cy < half ? half : cy > ymax ? ymax : cy;
          const c = cy * w + cx;
          if (c !== bs && valid[c] && (free || guide![c] === lab)) {
            // a random candidate must be clearly better than the (possibly propagated, i.e.
            // coherent) current match: in weakly textured areas many sources are equally good and
            // jumping between them per pixel makes the vote average unrelated patches into blur
            const d = pdist(ti, c, best * COHERENCE);
            if (d < best * COHERENCE) {
              best = d;
              bs = c;
              bx = cx;
              by = cy;
            }
          }
        }
        nnf[ti] = bs;
        dist[ti] = best;
      }
    }
    // the very last vote of the finest level is the output: be strict there so that fine, low
    // contrast texture (wood grain) is copied rather than averaged away
    vote(true, true, final && it === emIters - 1 ? ROBUST_K_FINAL : ROBUST_K);
  }
  return { nnf, mean, covered };
}

/**
 * Removes the masked object (mask >= 128) and synthesises plausible background with multi-scale
 * PatchMatch (coarse-to-fine, weighted patch voting), seeded by a push-pull diffusion fill.
 * Only a region around the mask is processed, so cost depends on the hole size rather than on
 * the image size. Deterministic. Returns a new image; pixels outside a thin feather ring around
 * the mask are untouched.
 */
export function inpaint(rgba: RgbaImage, mask: GrayImage, opts?: InpaintOptions): RgbaImage {
  const W = rgba.width;
  const H = rgba.height;
  if (mask.width !== W || mask.height !== H) throw new Error('inpaint: mask size mismatch');
  const N = W * H;
  const out: RgbaImage = { width: W, height: H, data: new Uint8ClampedArray(rgba.data) };
  if (opts?.guide && opts.guide.length !== N) throw new Error('inpaint: guide size mismatch');
  let patch = Math.max(3, Math.round(opts?.patchSize ?? 7)) | 1;
  const iterations = Math.max(1, Math.round(opts?.iterations ?? 4));
  const maxSize = Math.max(32, opts?.maxSize ?? 512);

  const hole0 = new Uint8Array(N);
  let count = 0;
  for (let i = 0; i < N; i++) {
    if (mask.data[i] >= 128) {
      hole0[i] = 1;
      count++;
    }
  }
  if (count === 0 || count === N) return out;

  // grow the hole slightly: soft object edges / fringe pixels must not survive as a ghost outline
  const GROW = 2;
  const dHole = edtSq(hole0, W, H);
  let holeFull = new Uint8Array(N);
  let grown = 0;
  for (let i = 0; i < N; i++) {
    if (dHole[i] <= GROW * GROW) {
      holeFull[i] = 1;
      grown++;
    }
  }
  if (grown === N) holeFull = hole0;

  // ---- region of interest ----
  let bx0 = W;
  let by0 = H;
  let bx1 = -1;
  let by1 = -1;
  for (let y = 0; y < H; y++) {
    const o = y * W;
    for (let x = 0; x < W; x++) {
      if (holeFull[o + x]) {
        if (x < bx0) bx0 = x;
        if (x > bx1) bx1 = x;
        if (y < by0) by0 = y;
        if (y > by1) by1 = y;
      }
    }
  }
  const bw = bx1 - bx0 + 1;
  const bh = by1 - by0 + 1;
  const margin = Math.min(512, Math.max(40, Math.round(0.75 * Math.max(bw, bh))));
  const rx0 = Math.max(0, bx0 - margin);
  const ry0 = Math.max(0, by0 - margin);
  const rx1 = Math.min(W, bx1 + 1 + margin);
  const ry1 = Math.min(H, by1 + 1 + margin);
  const w = rx1 - rx0;
  const h = ry1 - ry0;
  const n = w * h;

  const base: Level = {
    w,
    h,
    img: new Float32Array(n * C),
    hole: new Uint8Array(n),
    guide: opts?.guide ? new Uint8Array(n) : null,
  };
  const src = rgba.data;
  for (let y = 0; y < h; y++) {
    const so = (y + ry0) * W + rx0;
    const o = y * w;
    for (let x = 0; x < w; x++) {
      const s4 = (so + x) * 4;
      const i = o + x;
      base.hole[i] = holeFull[so + x];
      if (!base.hole[i]) {
        base.img[i * C] = src[s4];
        base.img[i * C + 1] = src[s4 + 1];
        base.img[i * C + 2] = src[s4 + 2];
      }
      if (base.guide) base.guide[i] = opts!.guide![so + x];
    }
  }

  computeEnergy(base);

  // ---- pyramid ----
  const inv = new Uint8Array(n);
  for (let i = 0; i < n; i++) inv[i] = 1 - base.hole[i];
  const dKnown = edtSq(inv, w, h); // distance from hole pixels to nearest known pixel
  let inR = 0;
  for (let i = 0; i < n; i++) if (base.hole[i] && dKnown[i] > inR) inR = dKnown[i];
  inR = Math.sqrt(inR);
  while (patch > 3 && Math.min(w, h) < patch * 2) patch -= 2;
  const levels: Level[] = [base];
  while (levels.length < 10) {
    const top = levels[levels.length - 1];
    const scale = 1 << (levels.length - 1);
    const mustShrink = Math.max(top.w, top.h) > maxSize;
    // coarse enough once a patch centred anywhere in the hole still reaches known pixels; going
    // further only shrinks the pool of source patches and lets one bad coarse decision dominate
    if (!mustShrink && inR / scale <= (patch >> 1) + 0.5) break;
    if (Math.min(top.w, top.h) < patch * 6 && !mustShrink) break;
    if (Math.min(top.w, top.h) < 2) break;
    levels.push(downLevel(top));
  }

  // ---- seed the coarsest level with a smooth fill ----
  {
    const top = levels[levels.length - 1];
    const tn = top.w * top.h;
    const ch: Float32Array[] = [];
    for (let c = 0; c < C; c++) ch.push(new Float32Array(tn));
    const wt = new Float32Array(tn);
    for (let i = 0; i < tn; i++) {
      for (let c = 0; c < C; c++) ch[c][i] = top.img[i * C + c];
      wt[i] = top.hole[i] ? 0 : 1;
    }
    pushPull(ch, wt, top.w, top.h, 2);
    for (let i = 0; i < tn; i++) {
      if (top.hole[i]) for (let c = 0; c < C; c++) top.img[i * C + c] = ch[c][i];
    }
  }

  const rng = makeRng(0x5eed1234);
  onionPeel(levels[levels.length - 1], patch, rng);

  // ---- coarse to fine ----
  let prev: { nnf: Int32Array; w: number; h: number } | null = null;
  let last: SolveResult | null = null;
  for (let li = levels.length - 1; li >= 0; li--) {
    const lv = levels[li];
    const coarsest = li === levels.length - 1;
    if (!coarsest) upsampleInto(lv, levels[li + 1]);
    const light = !coarsest && Math.max(lv.w, lv.h) > maxSize;
    const em = light ? 1 : coarsest ? iterations * 3 : iterations + Math.min(li, 4);
    const res = solveLevel(lv, prev, patch, em, light, li === 0, rng);
    prev = res ? { nnf: res.nnf, w: lv.w, h: lv.h } : null;
    if (li === 0) last = res;
  }

  // ---- seam correction + feather + composite ----
  const S = base.img;
  const dr = new Float32Array(n);
  const dg = new Float32Array(n);
  const db = new Float32Array(n);
  const ring = new Float32Array(n);
  let haveRing = false;
  if (last) {
    const { mean, covered } = last;
    for (let y = 0; y < h; y++) {
      const so = (y + ry0) * W + rx0;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (base.hole[i] || !covered[i]) continue;
        const s4 = (so + x) * 4;
        // S on the ring = what the synthesis "thinks" the known pixel looks like
        S[i * C] = mean[i * 3];
        S[i * C + 1] = mean[i * 3 + 1];
        S[i * C + 2] = mean[i * 3 + 2];
        dr[i] = src[s4] - S[i * C];
        dg[i] = src[s4 + 1] - S[i * C + 1];
        db[i] = src[s4 + 2] - S[i * C + 2];
        ring[i] = 1;
        haveRing = true;
      }
    }
  }
  if (haveRing) {
    // low-pass the ring difference (normalised blur), then extend it smoothly into the hole
    const tmp = new Float32Array(n);
    const rb = boxBlur(ring, w, h, SEAM_BLUR, new Float32Array(n), tmp);
    boxBlur(dr, w, h, SEAM_BLUR, dr, tmp);
    boxBlur(dg, w, h, SEAM_BLUR, dg, tmp);
    boxBlur(db, w, h, SEAM_BLUR, db, tmp);
    for (let i = 0; i < n; i++) {
      if (ring[i]) {
        const k = 1 / rb[i];
        dr[i] *= k;
        dg[i] *= k;
        db[i] *= k;
      } else {
        dr[i] = dg[i] = db[i] = 0;
      }
    }
    pushPull([dr, dg, db], ring, w, h, 1);
  }
  const dEdge = edtSq(base.hole, w, h);
  const FEATHER = 3;
  // the correction is meant for gentle lighting / exposure mismatches only: small, low-pass and
  // fading out into the hole. Large rim differences mean a structural mismatch it cannot fix.
  const LIM = 14;
  const od = out.data;
  for (let y = 0; y < h; y++) {
    const so = (y + ry0) * W + rx0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      let wt: number;
      if (base.hole[i]) wt = 1;
      else if (ring[i] && dEdge[i] < FEATHER * FEATHER) wt = 1 - Math.sqrt(dEdge[i]) / FEATHER;
      else continue;
      const s4 = (so + x) * 4;
      const fade = base.hole[i] ? Math.exp(-Math.sqrt(dKnown[i]) / SEAM_FADE) : 1;
      for (let c = 0; c < 3; c++) {
        let d = c === 0 ? dr[i] : c === 1 ? dg[i] : db[i];
        d = (d < -LIM ? -LIM : d > LIM ? LIM : d) * fade;
        const v = S[i * C + c] + d;
        od[s4 + c] = wt >= 1 ? v + 0.5 : od[s4 + c] * (1 - wt) + v * wt + 0.5;
      }
    }
  }
  return out;
}

/**
 * Smoothly fills `src` inside the mask (>=128) from the values around it (push-pull +
 * Laplace relaxation => membrane-like surface). Non-finite source samples are treated as unknown
 * too. If nothing is known the input is returned unchanged (copy).
 */
export function fillFloat(src: FloatImage, mask: GrayImage): FloatImage {
  const { width: w, height: h } = src;
  if (mask.width !== w || mask.height !== h) throw new Error('fillFloat: mask size mismatch');
  const n = w * h;
  const data = new Float32Array(src.data);
  const wt = new Float32Array(n);
  let known = 0;
  for (let i = 0; i < n; i++) {
    if (mask.data[i] < 128 && Number.isFinite(data[i])) {
      wt[i] = 1;
      known++;
    } else data[i] = 0;
  }
  if (known === 0) return { width: w, height: h, data: new Float32Array(src.data) };
  if (known === n) return { width: w, height: h, data };
  pushPull([data], wt, w, h, 2);
  // a few full-resolution relaxation sweeps to remove residual grid structure
  for (let it = 0; it < 4; it++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (wt[i]) continue;
        const l = x > 0 ? data[i - 1] : data[i];
        const r = x < w - 1 ? data[i + 1] : data[i];
        const u = y > 0 ? data[i - w] : data[i];
        const d = y < h - 1 ? data[i + w] : data[i];
        data[i] = (l + r + u + d) * 0.25;
      }
    }
  }
  return { width: w, height: h, data };
}
