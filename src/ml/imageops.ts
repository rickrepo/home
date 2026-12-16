/**
 * Pure (DOM-free) pixel helpers used by the ML worker. Kept separate so they can be unit tested.
 */

/** Network input size for an image, keeping aspect ratio, both sides a multiple of `multiple`. */
export function fitSize(
  width: number, height: number, target: number, fit: 'long' | 'short', multiple: number,
): { width: number; height: number } {
  const ref = fit === 'long' ? Math.max(width, height) : Math.min(width, height);
  const s = target / ref;
  const round = (v: number) => Math.max(multiple, Math.round((v * s) / multiple) * multiple);
  return { width: round(width), height: round(height) };
}

const LUT_N = 2048;
const LUT_RANGE = 10; // logits clamped to [-10, 10]
let sigmoidLut: Uint8Array | null = null;
function getSigmoidLut(): Uint8Array {
  if (!sigmoidLut) {
    sigmoidLut = new Uint8Array(LUT_N + 1);
    for (let i = 0; i <= LUT_N; i++) {
      const x = (i / LUT_N) * 2 * LUT_RANGE - LUT_RANGE;
      sigmoidLut[i] = Math.round(255 / (1 + Math.exp(-x)));
    }
  }
  return sigmoidLut;
}

/**
 * Bilinearly upsamples a logit map and applies sigmoid -> 0..255 (soft, not thresholded).
 *
 * `src` is `sw`x`sh` (row-major, starting at `offset`), but only its top-left `validW`x`validH`
 * cells (may be fractional) correspond to the image (SAM pads the image to a square); that valid
 * region is stretched over the `outW`x`outH` output. Pixel centres are at +0.5 (align_corners=false).
 *
 * For speed only the bounding box of cells whose logit exceeds ~1% probability is evaluated;
 * everything else stays 0.
 */
export function upsampleLogitsToAlpha(
  src: Float32Array, sw: number, sh: number, validW: number, validH: number,
  outW: number, outH: number, offset = 0,
): Uint8Array {
  const out = new Uint8Array(outW * outH);
  const lut = getSigmoidLut();
  const vw = Math.min(sw, Math.max(1, Math.ceil(validW)));
  const vh = Math.min(sh, Math.max(1, Math.ceil(validH)));

  // Bounding box (in logit cells) of anything that could be visible.
  const T = -4.6;
  let x0 = vw, y0 = vh, x1 = -1, y1 = -1;
  for (let y = 0; y < vh; y++) {
    const row = offset + y * sw;
    for (let x = 0; x < vw; x++) {
      if (src[row + x] > T) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return out;
  const sx = validW / outW;
  const sy = validH / outH;
  // cell c influences output pixels whose source coordinate lies in (c-1, c+1)
  const px0 = Math.max(0, Math.floor((x0 - 1 + 0.5) / sx - 0.5));
  const px1 = Math.min(outW - 1, Math.ceil((x1 + 1 + 0.5) / sx - 0.5));
  const py0 = Math.max(0, Math.floor((y0 - 1 + 0.5) / sy - 0.5));
  const py1 = Math.min(outH - 1, Math.ceil((y1 + 1 + 0.5) / sy - 0.5));

  // Precompute horizontal taps.
  const n = px1 - px0 + 1;
  const xi0 = new Int32Array(n);
  const xi1 = new Int32Array(n);
  const xf = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let u = (px0 + i + 0.5) * sx - 0.5;
    if (u < 0) u = 0;
    else if (u > vw - 1) u = vw - 1;
    const f = Math.floor(u);
    xi0[i] = f;
    xi1[i] = Math.min(vw - 1, f + 1);
    xf[i] = u - f;
  }
  const scale = LUT_N / (2 * LUT_RANGE);
  const rowBuf = new Float32Array(vw);
  for (let py = py0; py <= py1; py++) {
    let v = (py + 0.5) * sy - 0.5;
    if (v < 0) v = 0;
    else if (v > vh - 1) v = vh - 1;
    const f = Math.floor(v);
    const fy = v - f;
    const r0 = offset + f * sw;
    const r1 = offset + Math.min(vh - 1, f + 1) * sw;
    // vertical lerp once per source column, then horizontal lerp per output pixel
    for (let x = 0; x < vw; x++) rowBuf[x] = src[r0 + x] + (src[r1 + x] - src[r0 + x]) * fy;
    const o = py * outW + px0;
    for (let i = 0; i < n; i++) {
      const a = rowBuf[xi0[i]];
      const l = a + (rowBuf[xi1[i]] - a) * xf[i];
      let k = (l + LUT_RANGE) * scale;
      if (k < 0) k = 0; else if (k > LUT_N) k = LUT_N;
      out[o + i] = lut[(k + 0.5) | 0];
    }
  }
  return out;
}

export interface CandidateStats {
  /** SAM's predicted IoU for the candidate. */
  score: number;
  /** Fraction of the (valid) image area with logit > 0. */
  area: number;
  /** Fraction of prompts the candidate contradicts (positive point outside / negative point inside). */
  violations: number;
  /** Bounding box of logit > 0, in logit cells, [x0, y0, x1, y1] inclusive; null when empty. */
  bbox: [number, number, number, number] | null;
}

/** Per-candidate stats computed on the low-res logits. Points are in logit-cell coordinates. */
export function candidateStats(
  logits: Float32Array, count: number, sw: number, sh: number, validW: number, validH: number,
  scores: ArrayLike<number>, points: Array<{ x: number; y: number; label: 0 | 1 }>,
): CandidateStats[] {
  const vw = Math.min(sw, Math.max(1, Math.ceil(validW)));
  const vh = Math.min(sh, Math.max(1, Math.ceil(validH)));
  const stats: CandidateStats[] = [];
  for (let c = 0; c < count; c++) {
    const off = c * sw * sh;
    let on = 0, x0 = vw, y0 = vh, x1 = -1, y1 = -1;
    for (let y = 0; y < vh; y++) {
      const row = off + y * sw;
      for (let x = 0; x < vw; x++) {
        if (logits[row + x] > 0) {
          on++;
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    let bad = 0;
    for (const p of points) {
      const x = Math.min(vw - 1, Math.max(0, Math.floor(p.x)));
      const y = Math.min(vh - 1, Math.max(0, Math.floor(p.y)));
      const inside = logits[off + y * sw + x] > 0;
      if (inside !== (p.label === 1)) bad++;
    }
    stats.push({
      score: Number(scores[c]), area: on / (vw * vh),
      violations: points.length ? bad / points.length : 0,
      bbox: on ? [x0, y0, x1, y1] : null,
    });
  }
  return stats;
}

export interface SelectOptions {
  /** Exactly one positive point and nothing else. */
  singlePositiveTap: boolean;
  maxSingleTapArea: number;
  singleTapScoreMargin: number;
  multiPromptScoreMargin: number;
  /** Box prompt in logit cells [x0, y0, x1, y1], if any. */
  box?: [number, number, number, number];
}

/**
 * Chooses one of SAM's (usually 3) mask candidates.
 *
 * SAM answers an ambiguous prompt with up to three nested masks (roughly sub-part / part / whole),
 * each with a predicted IoU ("score"). Heuristic:
 *
 * - Single positive tap, no box (the "lift this piece of furniture" gesture):
 *   candidates that do not contain the tap, are empty, or cover more than `maxSingleTapArea` of
 *   the image (that is the room / floor / wall, not an object) are discarded. Among the rest we
 *   find the best score, then take the LARGEST candidate whose score is within
 *   `singleTapScoreMargin` of it. So a clearly best-scored mask wins (tapping an ottoman in front
 *   of its armchair selects the ottoman, 0.94 vs 0.78), but when scores are close we prefer the
 *   whole object over one of its parts (a cushion, a table top).
 * - A box: the candidate whose bounding box best matches the user's box (IoU), IoU score as a
 *   tie-breaker.
 * - Everything else (several points, exclude points): only candidates that respect every point
 *   are considered (positive inside, negative outside; if none does, those with the fewest
 *   contradictions), so "exclude" taps really exclude. SAM's scores favour tiny fragments for
 *   multi-point prompts (e.g. just the arm of a chair, 0.80, over the chair, 0.67), so among those
 *   we take the LARGEST candidate whose score is within `multiPromptScoreMargin` of the best: the
 *   points already bound the selection, and the user can always add another exclude tap.
 */
export function selectCandidate(stats: CandidateStats[], opts: SelectOptions): number {
  const idx = stats.map((_, i) => i);
  const argmax = (pool: number[], value: (i: number) => number) =>
    pool.reduce((a, b) => (value(b) > value(a) ? b : a));
  const general = () => {
    const nonEmpty = idx.filter((i) => stats[i].bbox);
    if (!nonEmpty.length) return argmax(idx, (i) => stats[i].score);
    const fewest = Math.min(...nonEmpty.map((i) => stats[i].violations));
    const ok = nonEmpty.filter((i) => stats[i].violations === fewest);
    const best = Math.max(...ok.map((i) => stats[i].score));
    return argmax(ok.filter((i) => stats[i].score >= best - opts.multiPromptScoreMargin), (i) => stats[i].area);
  };

  if (opts.box) {
    const [bx0, by0, bx1, by1] = opts.box;
    const fit = (i: number) => {
      const b = stats[i].bbox;
      if (!b) return -10;
      const iw = Math.min(bx1, b[2] + 1) - Math.max(bx0, b[0]);
      const ih = Math.min(by1, b[3] + 1) - Math.max(by0, b[1]);
      const inter = Math.max(0, iw) * Math.max(0, ih);
      const union = (bx1 - bx0) * (by1 - by0) + (b[2] + 1 - b[0]) * (b[3] + 1 - b[1]) - inter;
      return inter / Math.max(1e-6, union) + 0.1 * stats[i].score - stats[i].violations;
    };
    return argmax(idx, fit);
  }
  if (!opts.singlePositiveTap) return general();
  const ok = idx.filter((i) => stats[i].bbox && stats[i].area <= opts.maxSingleTapArea && stats[i].violations === 0);
  if (!ok.length) return general();
  const best = Math.max(...ok.map((i) => stats[i].score));
  return argmax(ok.filter((i) => stats[i].score >= best - opts.singleTapScoreMargin), (i) => stats[i].area);
}

/** Multiplies an alpha mask by a box with a soft (linear, `feather` px) edge. In place. */
export function clipAlphaToBox(
  alpha: Uint8Array, width: number, height: number,
  box: { x: number; y: number; width: number; height: number }, feather: number,
): void {
  const x0 = box.x, y0 = box.y, x1 = box.x + box.width, y1 = box.y + box.height;
  const f = Math.max(1e-3, feather);
  for (let y = 0; y < height; y++) {
    const wy = Math.min(1, Math.max(0, Math.min(y + 0.5 - (y0 - f), y1 + f - (y + 0.5)) / f));
    const row = y * width;
    if (wy === 0) { alpha.fill(0, row, row + width); continue; }
    for (let x = 0; x < width; x++) {
      const v = alpha[row + x];
      if (!v) continue;
      const wx = Math.min(1, Math.max(0, Math.min(x + 0.5 - (x0 - f), x1 + f - (x + 0.5)) / f));
      const w = wx * wy;
      if (w < 1) alpha[row + x] = (v * w + 0.5) | 0;
    }
  }
}
