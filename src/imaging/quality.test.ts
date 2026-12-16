import { describe, it, expect } from 'vitest';
import { sharpness, exposureClipping, frameSignature, signatureDistance, selectKeyframes, blurGray } from './index';
import { rgbaFrom, grayFrom, noise } from './testutil';

const tex = (seed = 1) => rgbaFrom(96, 80, (x, y) => {
  const v = 60 + 140 * noise(x >> 1, y >> 1, seed);
  return [v, v, v];
});

describe('sharpness', () => {
  it('is 0 for flat and tiny images', () => {
    expect(sharpness(rgbaFrom(40, 40, () => [90, 90, 90]))).toBe(0);
    expect(sharpness(rgbaFrom(1, 1, () => [9, 9, 9]))).toBe(0);
    expect(sharpness(rgbaFrom(2, 50, (x, y) => [y * 5, 0, 0]))).toBe(0);
  });
  it('drops when the image is blurred', () => {
    const img = tex();
    const g = blurGray(grayFrom(96, 80, (x, y) => img.data[(y * 96 + x) * 4]), 2);
    const blurred = rgbaFrom(96, 80, (x, y) => [g.data[y * 96 + x], g.data[y * 96 + x], g.data[y * 96 + x]]);
    const a = sharpness(img);
    const b = sharpness(blurred);
    expect(a).toBeGreaterThan(100);
    expect(b).toBeLessThan(a * 0.2);
  });
  it('handles images larger than the internal working size', () => {
    const big = rgbaFrom(900, 500, (x, y) => ((x >> 4) + (y >> 4)) % 2 ? [220, 220, 220] : [30, 30, 30]);
    expect(sharpness(big)).toBeGreaterThan(10);
  });
});

describe('exposureClipping', () => {
  it('reports fractions of blown / crushed pixels', () => {
    const img = rgbaFrom(10, 10, (x) => (x < 3 ? [255, 255, 255] : x < 5 ? [0, 0, 0] : [120, 120, 120]));
    const c = exposureClipping(img);
    expect(c.over).toBeCloseTo(0.3, 6);
    expect(c.under).toBeCloseTo(0.2, 6);
  });
  it('is zero for a mid-grey image and for an empty image', () => {
    expect(exposureClipping(rgbaFrom(4, 4, () => [128, 128, 128]))).toEqual({ over: 0, under: 0 });
    expect(exposureClipping({ width: 0, height: 0, data: new Uint8ClampedArray(0) })).toEqual({ over: 0, under: 0 });
  });
});

describe('frameSignature / signatureDistance', () => {
  it('is 256 long, zero for flat images and for 1px images', () => {
    const s = frameSignature(rgbaFrom(50, 30, () => [77, 77, 77]));
    expect(s.length).toBe(256);
    expect(Array.from(s).every((v) => v === 0)).toBe(true);
    expect(frameSignature(rgbaFrom(1, 1, () => [200, 10, 10])).length).toBe(256);
  });
  it('is invariant to exposure/contrast and resolution, sensitive to content', () => {
    const a = rgbaFrom(120, 90, (x, y) => { const v = 40 + x + 60 * Math.sin(y / 9); return [v, v, v]; });
    const brighter = rgbaFrom(120, 90, (x, y) => { const v = (40 + x + 60 * Math.sin(y / 9)) * 0.6 + 50; return [v, v, v]; });
    const small = rgbaFrom(60, 45, (x, y) => { const v = 40 + 2 * x + 60 * Math.sin((2 * y) / 9); return [v, v, v]; });
    const other = rgbaFrom(120, 90, (x, y) => { const v = 40 + y * 2 + 60 * Math.sin(x / 5); return [v, v, v]; });
    const sa = frameSignature(a);
    expect(signatureDistance(sa, sa)).toBe(0);
    expect(signatureDistance(sa, frameSignature(brighter))).toBeLessThan(0.05);
    expect(signatureDistance(sa, frameSignature(small))).toBeLessThan(0.15);
    expect(signatureDistance(sa, frameSignature(other))).toBeGreaterThan(0.8);
    const inv = frameSignature(rgbaFrom(120, 90, (x, y) => { const v = 215 - x - 60 * Math.sin(y / 9); return [v, v, v]; }));
    expect(signatureDistance(sa, inv)).toBeCloseTo(2, 1);
  });
  it('distance of empty signatures is 0', () => {
    expect(signatureDistance(new Float32Array(0), new Float32Array(0))).toBe(0);
  });
});

describe('selectKeyframes', () => {
  const sig = (k: number) => frameSignature(rgbaFrom(64, 64, (x, y) => {
    const v = 128 + 100 * Math.sin((x * Math.cos(k) + y * Math.sin(k)) / 6 + k * 3);
    return [v, v, v];
  }));
  it('returns [] for no frames or count <= 0', () => {
    expect(selectKeyframes([], 3)).toEqual([]);
    expect(selectKeyframes([{ sharpness: 1, signature: sig(0), time: 0 }], 0)).toEqual([]);
  });
  it('prefers the sharp frame of each distinct view, sorted by time', () => {
    const frames = [
      { sharpness: 20, signature: sig(0), time: 0 },
      { sharpness: 100, signature: sig(0), time: 1 },
      { sharpness: 15, signature: sig(1), time: 2 },
      { sharpness: 90, signature: sig(1), time: 3 },
      { sharpness: 95, signature: sig(2), time: 4 },
      { sharpness: 5, signature: sig(2), time: 5 },
    ];
    expect(selectKeyframes(frames, 3)).toEqual([1, 3, 4]);
    expect(selectKeyframes(frames, 1)).toEqual([1]);
  });
  it('never returns near-duplicates, so may return fewer than count', () => {
    const s = sig(0.3);
    const frames = [0, 1, 2, 3].map((t) => ({ sharpness: 10 + t, signature: s, time: t }));
    expect(selectKeyframes(frames, 3)).toEqual([3]);
  });
  it('works when every sharpness is 0', () => {
    const frames = [0, 1, 2].map((t) => ({ sharpness: 0, signature: sig(t), time: t }));
    expect(selectKeyframes(frames, 2).length).toBe(2);
  });
});
