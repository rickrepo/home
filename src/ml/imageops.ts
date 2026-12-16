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
    let on = 0;
    for (let y = 0; y < vh; y++) {
      const row = off + y * sw;
      for (let x = 0; x < vw; x++) if (logits[row + x] > 0) on++;
    }
    let bad = 0;
    for (const p of points) {
      const x = Math.min(vw - 1, Math.max(0, Math.floor(p.x)));
      const y = Math.min(vh - 1, Math.max(0, Math.floor(p.y)));
      const inside = logits[off + y * sw + x] > 0;
      if (inside !== (p.label === 1)) bad++;
    }
    stats.push({ score: Number(scores[c]), area: on / (vw * vh), violations: points.length ? bad / points.length : 0 });
  }
  return stats;
}

/**
 * Chooses one of SAM's (usually 3) mask candidates.
 *
 * SAM answers an ambiguous prompt with nested masks: sub-part / part / whole object, each with
 * a predicted IoU. Heuristic:
 *
 * - Single positive tap, no box (the "lift this piece of furniture" gesture): the smallest
 *   candidate is usually a sub-part (a cushion, a table top), so we only consider the LARGER TWO
 *   by area, drop any that covers more than `maxSingleTapArea` of the image (that is the room /
 *   floor / wall, not an object) or that does not contain the tap, and take the higher IoU score
 *   of what remains. If nothing remains we fall back to the general rule.
 * - Everything else (several points, negative points, a box): the prompt is no longer ambiguous,
 *   so we take the best IoU score, minus a strong penalty for candidates that contradict a prompt
 *   point (so "exclude" taps really exclude).
 */
export function selectCandidate(
  stats: CandidateStats[], opts: { singlePositiveTap: boolean; maxSingleTapArea: number },
): number {
  const idx = stats.map((_, i) => i);
  const general = () => {
    let best = 0, bestV = -Infinity;
    for (const i of idx) {
      const s = stats[i];
      const v = s.score - s.violations - (s.area === 0 ? 10 : 0);
      if (v > bestV) { bestV = v; best = i; }
    }
    return best;
  };
  if (!opts.singlePositiveTap || stats.length < 3) return general();
  const byArea = [...idx].sort((a, b) => stats[b].area - stats[a].area);
  const pool = byArea.slice(0, 2).filter(
    (i) => stats[i].area > 0 && stats[i].area <= opts.maxSingleTapArea && stats[i].violations === 0,
  );
  if (!pool.length) {
    const ok = idx.filter((i) => stats[i].area > 0 && stats[i].area <= opts.maxSingleTapArea && stats[i].violations === 0);
    if (!ok.length) return general();
    return ok.reduce((a, b) => (stats[b].score > stats[a].score ? b : a));
  }
  return pool.reduce((a, b) => (stats[b].score > stats[a].score ? b : a));
}
