import { describe, it, expect } from 'vitest';
import { inpaint, fillFloat } from './index';
import { rgbaFrom, grayFrom, floatFrom, noise } from './testutil';
import type { RgbaImage, GrayImage } from '../core/types';

const rectMask = (w: number, h: number, x0: number, y0: number, x1: number, y1: number): GrayImage =>
  grayFrom(w, h, (x, y) => (x >= x0 && x < x1 && y >= y0 && y < y1 ? 255 : 0));

/** max abs RGB difference between a and b over pixels where sel(x,y) */
function maxDiff(a: RgbaImage, b: RgbaImage, sel: (x: number, y: number) => boolean): number {
  let m = 0;
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    if (!sel(x, y)) continue;
    const i = (y * a.width + x) * 4;
    for (let c = 0; c < 3; c++) m = Math.max(m, Math.abs(a.data[i + c] - b.data[i + c]));
  }
  return m;
}

describe('inpaint', () => {
  it('fills a hole in a constant image with that constant', () => {
    const W = 96, H = 80;
    const clean = rgbaFrom(W, H, () => [120, 80, 200]);
    const mask = rectMask(W, H, 30, 25, 60, 55);
    const dirty = rgbaFrom(W, H, (x, y) => (mask.data[y * W + x] ? [255, 0, 0] : [120, 80, 200]));
    const out = inpaint(dirty, mask);
    expect(out.width).toBe(W);
    expect(out.data.length).toBe(W * H * 4);
    expect(maxDiff(out, clean, () => true)).toBeLessThanOrEqual(1);
  });

  it('does not mutate inputs, keeps alpha, and only touches the mask plus a thin ring', () => {
    const W = 120, H = 100;
    const img = rgbaFrom(W, H, (x, y) => [60 + 120 * noise(x, y, 1), 100 + x, 90 + y, 200]);
    const mask = rectMask(W, H, 40, 30, 80, 70);
    for (let i = 0; i < W * H; i++) if (mask.data[i]) img.data[i * 4] = 255;
    const before = new Uint8ClampedArray(img.data);
    const mBefore = new Uint8Array(mask.data);
    const out = inpaint(img, mask);
    expect(Array.from(img.data)).toEqual(Array.from(before));
    expect(Array.from(mask.data)).toEqual(Array.from(mBefore));
    for (let i = 0; i < W * H; i++) expect(out.data[i * 4 + 3]).toBe(200);
    const far = (x: number, y: number) => x < 32 || x >= 88 || y < 22 || y >= 78;
    expect(maxDiff(out, img, far)).toBe(0);
    // the object colour is gone
    let reds = 0;
    for (let i = 0; i < W * H; i++) if (mask.data[i] && out.data[i * 4] > 240) reds++;
    expect(reds).toBe(0);
  });

  it('continues a smooth gradient', () => {
    const W = 128, H = 96;
    const clean = rgbaFrom(W, H, (x, y) => [40 + x, 60 + y, 128]);
    const mask = rectMask(W, H, 50, 35, 80, 62);
    const dirty = rgbaFrom(W, H, (x, y) => (mask.data[y * W + x] ? [0, 0, 0] : [40 + x, 60 + y, 128]));
    const out = inpaint(dirty, mask);
    // every (R,G) pair is unique in this image, so exemplar copying cannot be exact; the
    // low-pass seam correction has to pull the copied patches onto the gradient
    expect(maxDiff(out, clean, () => true)).toBeLessThan(26);
    let sum = 0;
    for (let i = 0; i < W * H; i++) if (mask.data[i]) sum += Math.abs(out.data[i * 4] - clean.data[i * 4]) + Math.abs(out.data[i * 4 + 1] - clean.data[i * 4 + 1]);
    expect(sum / (2 * 30 * 27)).toBeLessThan(6);
  });

  it('continues vertical stripes through the hole', () => {
    const W = 128, H = 100;
    const stripe = (x: number): [number, number, number] => ((x >> 3) & 1 ? [210, 200, 180] : [50, 60, 90]);
    const clean = rgbaFrom(W, H, (x) => stripe(x));
    const mask = rectMask(W, H, 44, 34, 86, 66);
    const dirty = rgbaFrom(W, H, (x, y) => (mask.data[y * W + x] ? [0, 255, 0] : stripe(x)));
    const out = inpaint(dirty, mask);
    let bad = 0;
    let cnt = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (!mask.data[y * W + x]) continue;
      cnt++;
      const i = (y * W + x) * 4;
      if (Math.abs(out.data[i] - clean.data[i]) > 40) bad++;
    }
    expect(bad / cnt).toBeLessThan(0.03);
  });

  it('keeps texture energy instead of blurring', () => {
    const W = 160, H = 140;
    const img = rgbaFrom(W, H, (x, y) => { const v = 70 + 110 * noise(x, y, 9); return [v, v * 0.9, v * 0.8]; });
    const mask = rectMask(W, H, 55, 45, 105, 95);
    const out = inpaint(img, mask);
    const lapVar = (x0: number, y0: number, x1: number, y1: number) => {
      let s = 0, s2 = 0, n = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
        const g = (xx: number, yy: number) => out.data[(yy * W + xx) * 4];
        const v = g(x - 1, y) + g(x + 1, y) + g(x, y - 1) + g(x, y + 1) - 4 * g(x, y);
        s += v; s2 += v * v; n++;
      }
      return s2 / n - (s / n) ** 2;
    };
    const inside = lapVar(60, 50, 100, 90);
    const outside = lapVar(5, 5, 45, 135);
    expect(inside).toBeGreaterThan(outside * 0.5);
    let mean = 0;
    for (let y = 50; y < 90; y++) for (let x = 60; x < 100; x++) mean += out.data[(y * W + x) * 4];
    expect(Math.abs(mean / 1600 - 125)).toBeLessThan(8);
  });

  it('honours the guide: a hole pixel copies only from its own label', () => {
    const W = 140, H = 110;
    // top half "wall" (blue-ish), bottom half "floor" (orange); object straddles the boundary
    const col = (y: number): [number, number, number] => (y < 55 ? [60, 90, 190] : [200, 130, 50]);
    const mask = rectMask(W, H, 50, 30, 90, 85);
    const img = rgbaFrom(W, H, (x, y) => (mask.data[y * W + x] ? [0, 0, 0] : col(y)));
    // the guide says the wall/floor boundary runs lower (y=70) behind the object
    const guide = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const inHole = mask.data[y * W + x] > 0;
      guide[y * W + x] = (inHole ? y >= 70 : y >= 55) ? 1 : 0;
    }
    const out = inpaint(img, mask, { guide });
    let wrong = 0, cnt = 0;
    for (let y = 34; y < 81; y++) for (let x = 54; x < 86; x++) {
      if (Math.abs(y - 70) < 3) continue;
      cnt++;
      const blue = out.data[(y * W + x) * 4 + 2] > 120;
      if (blue !== y < 70) wrong++;
    }
    expect(wrong / cnt).toBeLessThan(0.03);
  });

  it('drops the guide constraint for a label that has no source pixels', () => {
    const W = 80, H = 70;
    const mask = rectMask(W, H, 30, 25, 50, 45);
    const img = rgbaFrom(W, H, (x, y) => (mask.data[y * W + x] ? [255, 255, 255] : [30, 140, 60]));
    const guide = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) guide[i] = mask.data[i] ? 7 : 0;
    const out = inpaint(img, mask, { guide });
    expect(maxDiff(out, rgbaFrom(W, H, () => [30, 140, 60]), () => true)).toBeLessThanOrEqual(1);
  });

  it('is deterministic', () => {
    const W = 110, H = 90;
    const img = rgbaFrom(W, H, (x, y) => [255 * noise(x >> 2, y >> 2, 2), 255 * noise(x, y, 3), 100]);
    const mask = rectMask(W, H, 35, 30, 75, 60);
    const a = inpaint(img, mask);
    const b = inpaint(img, mask);
    expect(Array.from(a.data)).toEqual(Array.from(b.data));
  });

  it('empty mask and full mask return an unchanged copy', () => {
    const img = rgbaFrom(20, 16, (x, y) => [x * 10, y * 10, 5]);
    const none = inpaint(img, grayFrom(20, 16, () => 0));
    expect(Array.from(none.data)).toEqual(Array.from(img.data));
    expect(none.data).not.toBe(img.data);
    const all = inpaint(img, grayFrom(20, 16, () => 255));
    expect(Array.from(all.data)).toEqual(Array.from(img.data));
    // values below 128 do not count as mask
    const weak = inpaint(img, grayFrom(20, 16, () => 127));
    expect(Array.from(weak.data)).toEqual(Array.from(img.data));
  });

  it('handles masks touching borders and corners', () => {
    const W = 100, H = 90;
    const clean = rgbaFrom(W, H, (x) => [80 + x, 120, 60]);
    for (const m of [rectMask(W, H, 0, 0, 30, 30), rectMask(W, H, 70, 0, 100, 90), rectMask(W, H, 0, 60, 100, 90)]) {
      const dirty = rgbaFrom(W, H, (x, y) => (m.data[y * W + x] ? [255, 0, 255] : [80 + x, 120, 60]));
      const out = inpaint(dirty, m);
      let magenta = 0;
      for (let i = 0; i < W * H; i++) if (out.data[i * 4] > 230 && out.data[i * 4 + 2] > 200) magenta++;
      expect(magenta).toBe(0);
      // green channel is constant in the source, so it must be constant in the fill
      let mg = 0;
      for (let i = 0; i < W * H; i++) mg = Math.max(mg, Math.abs(out.data[i * 4 + 1] - 120));
      expect(mg).toBeLessThanOrEqual(2);
      void clean;
    }
  });

  it('handles tiny images and single-pixel holes', () => {
    const one = rgbaFrom(1, 1, () => [9, 8, 7]);
    expect(Array.from(inpaint(one, grayFrom(1, 1, () => 255)).data)).toEqual([9, 8, 7, 255]);
    expect(Array.from(inpaint(one, grayFrom(1, 1, () => 0)).data)).toEqual([9, 8, 7, 255]);
    const row = rgbaFrom(9, 1, (x) => (x === 4 ? [255, 255, 255] : [50, 50, 50]));
    const r = inpaint(row, grayFrom(9, 1, (x) => (x === 4 ? 255 : 0)));
    expect(r.data[4 * 4]).toBeLessThan(60);
    const small = rgbaFrom(6, 5, (x, y) => (x === 2 && y === 2 ? [255, 255, 255] : [50, 70, 90]));
    const s = inpaint(small, grayFrom(6, 5, (x, y) => (x === 2 && y === 2 ? 255 : 0)));
    expect(Math.abs(s.data[(2 * 6 + 2) * 4] - 50)).toBeLessThanOrEqual(2);
    const img = rgbaFrom(64, 64, (x, y) => (x === 30 && y === 30 ? [255, 255, 255] : [50, 70, 90]));
    const o = inpaint(img, grayFrom(64, 64, (x, y) => (x === 30 && y === 30 ? 255 : 0)));
    expect(Math.abs(o.data[(30 * 64 + 30) * 4] - 50)).toBeLessThanOrEqual(1);
  });

  it('respects options (patchSize, iterations, maxSize) and rejects mismatched sizes', () => {
    const W = 200, H = 160;
    const img = rgbaFrom(W, H, (x, y) => { const v = 90 + 60 * noise(x >> 1, y >> 1, 4); return [v, v, v + 20]; });
    const mask = rectMask(W, H, 60, 50, 140, 110);
    for (let i = 0; i < W * H; i++) if (mask.data[i]) { img.data[i * 4] = 255; img.data[i * 4 + 1] = 0; }
    for (const opts of [{ patchSize: 5 }, { patchSize: 9, iterations: 1 }, { maxSize: 64 }, { patchSize: 4, maxSize: 1 }]) {
      const out = inpaint(img, mask, opts);
      let bad = 0;
      for (let i = 0; i < W * H; i++) {
        if (mask.data[i] && (out.data[i * 4] > 170 || out.data[i * 4 + 1] < 70)) bad++;
      }
      expect(bad).toBe(0);
    }
    expect(() => inpaint(img, grayFrom(10, 10, () => 0))).toThrow();
    expect(() => inpaint(img, mask, { guide: new Uint8Array(5) })).toThrow();
  });
});

describe('fillFloat', () => {
  it('reconstructs a plane across a hole', () => {
    const W = 64, H = 48;
    const plane = (x: number, y: number) => 2 + 0.05 * x + 0.02 * y;
    const mask = rectMask(W, H, 20, 15, 40, 32);
    const src = floatFrom(W, H, (x, y) => (mask.data[y * W + x] ? 99 : plane(x, y)));
    const out = fillFloat(src, mask);
    let m = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) m = Math.max(m, Math.abs(out.data[y * W + x] - plane(x, y)));
    expect(m).toBeLessThan(0.15);
    // known pixels are exact
    expect(out.data[0]).toBe(src.data[0]);
    expect(src.data[20 * W + 25]).toBe(99);
  });
  it('treats NaN / Infinity as unknown', () => {
    const W = 30, H = 20;
    const src = floatFrom(W, H, (x, y) => (x === 10 && y === 10 ? NaN : x === 11 && y === 10 ? Infinity : 5));
    const out = fillFloat(src, grayFrom(W, H, () => 0));
    for (let i = 0; i < W * H; i++) expect(out.data[i]).toBeCloseTo(5, 4);
  });
  it('fills border-touching holes with finite values within the known range', () => {
    const W = 40, H = 30;
    const mask = rectMask(W, H, 0, 0, 15, 30);
    const src = floatFrom(W, H, (x) => 1 + x * 0.1);
    const out = fillFloat(src, mask);
    for (let i = 0; i < W * H; i++) {
      expect(Number.isFinite(out.data[i])).toBe(true);
      expect(out.data[i]).toBeGreaterThan(0.9);
      expect(out.data[i]).toBeLessThan(5);
    }
  });
  it('nothing known / nothing masked / 1px / size mismatch', () => {
    const src = floatFrom(5, 4, (x) => x);
    const all = fillFloat(src, grayFrom(5, 4, () => 255));
    expect(Array.from(all.data)).toEqual(Array.from(src.data));
    expect(all.data).not.toBe(src.data);
    expect(Array.from(fillFloat(src, grayFrom(5, 4, () => 0)).data)).toEqual(Array.from(src.data));
    expect(fillFloat(floatFrom(1, 1, () => 3), grayFrom(1, 1, () => 255)).data[0]).toBe(3);
    expect(fillFloat(floatFrom(1, 1, () => 3), grayFrom(1, 1, () => 0)).data[0]).toBe(3);
    expect(() => fillFloat(src, grayFrom(4, 4, () => 0))).toThrow();
  });
});
