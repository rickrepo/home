import type { RgbaImage, GrayImage } from '../core/types';

export interface ColorStats {
  /** [luma, cb, cr] in linear light: luma 0..1 (Rec.709), cb = B - Y, cr = R - Y. */
  mean: [number, number, number];
  std: [number, number, number];
}

const TO_LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  TO_LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
const ENC_N = 4096;
const TO_SRGB = new Uint8Array(ENC_N + 1);
for (let i = 0; i <= ENC_N; i++) {
  const c = i / ENC_N;
  const v = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  TO_SRGB[i] = Math.round(Math.min(1, Math.max(0, v)) * 255);
}

const KR = 0.2126;
const KG = 0.7152;
const KB = 0.0722;

/**
 * Mean / std of linear luma and chroma (see ColorStats) over the pixels where `mask` is on.
 * The mask acts as a soft weight (0..255); without a mask the image's own alpha is the weight,
 * so transparent cutout pixels never count. Returns zeros when no pixel has weight.
 */
export function colorStats(rgba: RgbaImage, mask?: GrayImage): ColorStats {
  const n = rgba.width * rgba.height;
  if (mask && (mask.width !== rgba.width || mask.height !== rgba.height)) {
    throw new Error('colorStats: mask size mismatch');
  }
  const d = rgba.data;
  const m = mask?.data;
  let sw = 0;
  let sy = 0;
  let sb = 0;
  let sr = 0;
  let syy = 0;
  let sbb = 0;
  let srr = 0;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const wt = m ? m[i] : d[j + 3];
    if (wt === 0) continue;
    const r = TO_LIN[d[j]];
    const g = TO_LIN[d[j + 1]];
    const b = TO_LIN[d[j + 2]];
    const y = KR * r + KG * g + KB * b;
    const cb = b - y;
    const cr = r - y;
    sw += wt;
    sy += wt * y;
    sb += wt * cb;
    sr += wt * cr;
    syy += wt * y * y;
    sbb += wt * cb * cb;
    srr += wt * cr * cr;
  }
  if (sw === 0) return { mean: [0, 0, 0], std: [0, 0, 0] };
  const my = sy / sw;
  const mb = sb / sw;
  const mr = sr / sw;
  return {
    mean: [my, mb, mr],
    std: [
      Math.sqrt(Math.max(0, syy / sw - my * my)),
      Math.sqrt(Math.max(0, sbb / sw - mb * mb)),
      Math.sqrt(Math.max(0, srr / sw - mr * mr)),
    ],
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Moves the cutout's colour statistics `strength` (0..1, default 0.5) of the way toward `target`:
 *  - exposure: gain on linear luma (clamped to 0.4..2.5x),
 *  - contrast: luma spread around the mean (clamped to 0.75..1.35x),
 *  - white balance: per-channel gains that move the cutout's mean chromaticity toward the
 *    target's (each clamped to 0.8..1.25x relative to luma, so a red sofa stays red in a beige room).
 * All curves are smooth and monotonic, so no posterisation. Alpha is untouched.
 */
export function matchColor(cutout: RgbaImage, target: ColorStats, strength = 0.5): RgbaImage {
  const out: RgbaImage = { width: cutout.width, height: cutout.height, data: new Uint8ClampedArray(cutout.data) };
  const s = clamp(strength, 0, 1);
  if (s === 0 || cutout.width * cutout.height === 0) return out;
  const st = colorStats(cutout);
  const [my, mb, mr] = st.mean;
  const [ty, tb, tr] = target.mean;
  if (!(my > 1e-5) || !(ty > 1e-5)) return out;

  const gain = Math.pow(clamp(ty / my, 0.4, 2.5), s);
  const contrast =
    st.std[0] > 1e-4 && target.std[0] > 1e-4
      ? Math.pow(clamp(target.std[0] / my / (st.std[0] / my) / (ty / my), 0.75, 1.35), s)
      : 1;
  // mean colour as linear RGB relative to luma
  const sR = (my + mr) / my;
  const sB = (my + mb) / my;
  const sG = (1 - KR * sR - KB * sB) / KG;
  const tR = (ty + tr) / ty;
  const tB = (ty + tb) / ty;
  const tG = (1 - KR * tR - KB * tB) / KG;
  let gR = sR > 1e-3 && tR > 1e-3 ? Math.pow(clamp(tR / sR, 0.8, 1.25), s) : 1;
  let gG = sG > 1e-3 && tG > 1e-3 ? Math.pow(clamp(tG / sG, 0.8, 1.25), s) : 1;
  let gB = sB > 1e-3 && tB > 1e-3 ? Math.pow(clamp(tB / sB, 0.8, 1.25), s) : 1;
  // white balance must not change the mean luma (exposure is handled by `gain`)
  const norm = 1 / (KR * sR * gR + KG * sG * gG + KB * sB * gB);
  gR *= norm;
  gG *= norm;
  gB *= norm;

  const d = out.data;
  const n = cutout.width * cutout.height;
  const newMean = my * gain;
  for (let j = 0; j < n * 4; j += 4) {
    if (d[j + 3] === 0) continue;
    let r = TO_LIN[d[j]] * gR;
    let g = TO_LIN[d[j + 1]] * gG;
    let b = TO_LIN[d[j + 2]] * gB;
    const y = KR * r + KG * g + KB * b;
    // exposure + contrast as a luma-ratio so hue/saturation are preserved
    let y2 = (y * gain - newMean) * contrast + newMean;
    if (y2 < 0) y2 = 0;
    const k = y > 1e-6 ? y2 / y : gain;
    r *= k;
    g *= k;
    b *= k;
    // soft highlight roll-off instead of hard clipping
    const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
    if (mx > 0.8) {
      const c = (0.8 + 0.2 * Math.tanh((mx - 0.8) / 0.2)) / mx;
      r *= c;
      g *= c;
      b *= c;
    }
    d[j] = TO_SRGB[(r * ENC_N + 0.5) | 0];
    d[j + 1] = TO_SRGB[(g * ENC_N + 0.5) | 0];
    d[j + 2] = TO_SRGB[(b * ENC_N + 0.5) | 0];
  }
  return out;
}
