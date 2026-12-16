import { describe, it, expect } from 'vitest';
import { colorStats, matchColor } from './index';
import { rgbaFrom, grayFrom, noise } from './testutil';

describe('colorStats', () => {
  it('white -> luma 1, no chroma, no spread', () => {
    const s = colorStats(rgbaFrom(5, 5, () => [255, 255, 255]));
    expect(s.mean[0]).toBeCloseTo(1, 5);
    expect(s.mean[1]).toBeCloseTo(0, 5);
    expect(s.mean[2]).toBeCloseTo(0, 5);
    expect(s.std).toEqual([0, 0, 0]);
  });
  it('pure red: luma 0.2126, cr > 0, cb < 0', () => {
    const s = colorStats(rgbaFrom(3, 3, () => [255, 0, 0]));
    expect(s.mean[0]).toBeCloseTo(0.2126, 4);
    expect(s.mean[2]).toBeCloseTo(1 - 0.2126, 4);
    expect(s.mean[1]).toBeCloseTo(-0.2126, 4);
  });
  it('respects the mask, and the image alpha when no mask is given', () => {
    const img = rgbaFrom(8, 4, (x) => (x < 4 ? [255, 255, 255, 255] : [0, 0, 0, 0]));
    expect(colorStats(img).mean[0]).toBeCloseTo(1, 5);
    const left = grayFrom(8, 4, (x) => (x < 4 ? 255 : 0));
    const all = grayFrom(8, 4, () => 255);
    expect(colorStats(img, left).mean[0]).toBeCloseTo(1, 5);
    const sAll = colorStats(img, all);
    expect(sAll.mean[0]).toBeCloseTo(0.5, 5);
    expect(sAll.std[0]).toBeCloseTo(0.5, 5);
  });
  it('empty mask / fully transparent image -> zeros; mismatched mask throws', () => {
    const img = rgbaFrom(4, 4, () => [10, 200, 30]);
    expect(colorStats(img, grayFrom(4, 4, () => 0))).toEqual({ mean: [0, 0, 0], std: [0, 0, 0] });
    expect(colorStats(rgbaFrom(4, 4, () => [10, 200, 30, 0]))).toEqual({ mean: [0, 0, 0], std: [0, 0, 0] });
    expect(() => colorStats(img, grayFrom(3, 4, () => 255))).toThrow();
  });
});

describe('matchColor', () => {
  const cut = rgbaFrom(40, 30, (x, y) => {
    const n = 40 * noise(x, y, 5);
    const inside = x > 4 && x < 35 && y > 4 && y < 25;
    return [150 + n, 90 + n, 60 + n, inside ? 255 : 0];
  });
  it('strength 0 is the identity and input is never mutated', () => {
    const before = new Uint8ClampedArray(cut.data);
    const target = colorStats(rgbaFrom(4, 4, () => [30, 30, 60]));
    const out = matchColor(cut, target, 0);
    expect(Array.from(out.data)).toEqual(Array.from(before));
    matchColor(cut, target, 1);
    expect(Array.from(cut.data)).toEqual(Array.from(before));
  });
  it('matching to its own stats changes (almost) nothing', () => {
    const out = matchColor(cut, colorStats(cut), 1);
    let mx = 0;
    for (let i = 0; i < cut.data.length; i++) mx = Math.max(mx, Math.abs(out.data[i] - cut.data[i]));
    expect(mx).toBeLessThanOrEqual(2);
  });
  it('moves exposure toward a darker / brighter target, monotonic in strength', () => {
    const y0 = colorStats(cut).mean[0];
    const dark = colorStats(rgbaFrom(8, 8, (x, y) => { const v = 40 + 30 * noise(x, y); return [v, v, v]; }));
    const half = colorStats(matchColor(cut, dark)).mean[0];
    const full = colorStats(matchColor(cut, dark, 1)).mean[0];
    expect(half).toBeLessThan(y0);
    expect(full).toBeLessThan(half);
    expect(full).toBeGreaterThan(dark.mean[0] * 0.9);
    const bright = colorStats(rgbaFrom(8, 8, (x, y) => { const v = 200 + 30 * noise(x, y); return [v, v, v]; }));
    expect(colorStats(matchColor(cut, bright, 1)).mean[0]).toBeGreaterThan(y0);
  });
  it('shifts white balance toward the target but keeps the object hue', () => {
    const blueRoom = colorStats(rgbaFrom(8, 8, () => [110, 120, 150]));
    const s0 = colorStats(cut);
    const s1 = colorStats(matchColor(cut, blueRoom, 1));
    expect(s1.mean[1] / s1.mean[0]).toBeGreaterThan(s0.mean[1] / s0.mean[0]); // bluer
    expect(s1.mean[2]).toBeGreaterThan(0); // still reddish
  });
  it('keeps alpha, leaves transparent pixels alone, never clips hard', () => {
    const bright = colorStats(rgbaFrom(4, 4, () => [250, 250, 250]));
    const out = matchColor(cut, bright, 1);
    for (let i = 0; i < 40 * 30; i++) {
      expect(out.data[i * 4 + 3]).toBe(cut.data[i * 4 + 3]);
      if (cut.data[i * 4 + 3] === 0) expect(out.data[i * 4]).toBe(cut.data[i * 4]);
    }
    let sat = 0;
    for (let i = 0; i < 40 * 30; i++) if (out.data[i * 4] === 255 && out.data[i * 4 + 3]) sat++;
    expect(sat).toBe(0);
  });
  it('degenerate inputs: black cutout, zero target, 1px, fully transparent', () => {
    const black = rgbaFrom(3, 3, () => [0, 0, 0]);
    const t = colorStats(rgbaFrom(2, 2, () => [200, 100, 50]));
    expect(Array.from(matchColor(black, t, 1).data)).toEqual(Array.from(black.data));
    expect(Array.from(matchColor(cut, { mean: [0, 0, 0], std: [0, 0, 0] }, 1).data)).toEqual(Array.from(cut.data));
    const one = matchColor(rgbaFrom(1, 1, () => [100, 100, 100]), t, 1);
    expect(one.data[3]).toBe(255);
    expect(one.data[0]).toBeGreaterThan(100);
    const clear = rgbaFrom(2, 2, () => [5, 6, 7, 0]);
    expect(Array.from(matchColor(clear, t, 1).data)).toEqual(Array.from(clear.data));
  });
});
