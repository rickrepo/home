import { describe, it, expect } from 'vitest';
import { resizeRgba, resizeGray, resizeFloat, cropRgba, cropGray, cropFloat } from './index';
import { rgbaFrom, grayFrom, floatFrom } from './testutil';

describe('resize', () => {
  it('area-averages when downscaling', () => {
    const g = grayFrom(4, 4, (x, y) => ((x >> 1) + (y >> 1)) % 2 ? 200 : 100);
    const s = resizeGray(g, 2, 2);
    expect(Array.from(s.data)).toEqual([100, 200, 200, 100]);
    // 2x2 checker of 0/255 averaged to a single pixel
    const c = grayFrom(2, 2, (x, y) => ((x + y) % 2 ? 255 : 0));
    expect(resizeGray(c, 1, 1).data[0]).toBe(128);
  });

  it('handles non-integer downscale factors with exact mean preservation', () => {
    const g = grayFrom(10, 7, (x, y) => (x * 20 + y * 5) % 256);
    const s = resizeGray(g, 3, 2);
    const mean = (a: Uint8Array) => a.reduce((p, c) => p + c, 0) / a.length;
    expect(Math.abs(mean(s.data) - mean(g.data))).toBeLessThan(1.5);
  });

  it('bilinear upscaling keeps constants and interpolates ramps', () => {
    const flat = resizeGray(grayFrom(3, 3, () => 77), 9, 5);
    expect(flat.data.every((v) => v === 77)).toBe(true);
    const ramp = resizeGray(grayFrom(2, 1, (x) => x * 200), 4, 1);
    // pixel centres at .25 .75 1.25 1.75 of source width 2 -> 0, 50, 150, 200
    expect(Array.from(ramp.data)).toEqual([0, 50, 150, 200]);
  });

  it('same size returns a copy', () => {
    const g = grayFrom(3, 2, (x, y) => x + y);
    const s = resizeGray(g, 3, 2);
    expect(s.data).not.toBe(g.data);
    expect(Array.from(s.data)).toEqual(Array.from(g.data));
  });

  it('rgba: opaque images stay opaque, colours average', () => {
    const img = rgbaFrom(2, 2, (x) => (x === 0 ? [255, 0, 0] : [0, 0, 255]));
    const s = resizeRgba(img, 1, 1);
    expect(Array.from(s.data)).toEqual([128, 0, 128, 255]);
  });

  it('rgba: colour is alpha weighted (no dark fringe from transparent pixels)', () => {
    const img = rgbaFrom(2, 1, (x) => (x === 0 ? [200, 100, 50, 255] : [0, 0, 0, 0]));
    const s = resizeRgba(img, 1, 1);
    expect(Array.from(s.data)).toEqual([200, 100, 50, 128]);
  });

  it('1px images and upscaling from 1px', () => {
    const one = rgbaFrom(1, 1, () => [10, 20, 30, 255]);
    const up = resizeRgba(one, 3, 2);
    for (let i = 0; i < 6; i++) expect(Array.from(up.data.slice(i * 4, i * 4 + 4))).toEqual([10, 20, 30, 255]);
    expect(resizeRgba(up, 1, 1).data[1]).toBe(20);
  });

  it('float: ignores NaN / non finite samples', () => {
    const f = floatFrom(2, 2, (x, y) => (x === 0 && y === 0 ? NaN : x === 1 && y === 1 ? Infinity : 4));
    const s = resizeFloat(f, 1, 1);
    expect(s.data[0]).toBeCloseTo(4, 5);
    const allNan = resizeFloat(floatFrom(2, 2, () => NaN), 1, 1);
    expect(Number.isNaN(allNan.data[0])).toBe(true);
    const up = resizeFloat(floatFrom(2, 1, (x) => (x === 0 ? 1 : NaN)), 4, 1);
    expect(up.data[0]).toBeCloseTo(1, 5);
    expect(up.data[1]).toBeCloseTo(1, 5); // the NaN neighbour is ignored, not blended
    expect(Number.isNaN(up.data[3])).toBe(true);
  });

  it('float: bilinear on finite data', () => {
    const up = resizeFloat(floatFrom(2, 1, (x) => x * 2), 4, 1);
    expect(Array.from(up.data).map((v) => +v.toFixed(3))).toEqual([0, 0.5, 1.5, 2]);
  });

  it('rejects bad sizes', () => {
    expect(() => resizeGray(grayFrom(2, 2, () => 0), 1.5, 2)).toThrow();
  });
});

describe('crop', () => {
  it('crops inside the image', () => {
    const g = grayFrom(5, 4, (x, y) => y * 10 + x);
    const c = cropGray(g, { x: 1, y: 2, width: 3, height: 2 });
    expect(c.width).toBe(3);
    expect(Array.from(c.data)).toEqual([21, 22, 23, 31, 32, 33]);
  });
  it('pads outside the image (0 / transparent / NaN)', () => {
    const g = grayFrom(2, 2, () => 9);
    const c = cropGray(g, { x: -1, y: -1, width: 3, height: 3 });
    expect(Array.from(c.data)).toEqual([0, 0, 0, 0, 9, 9, 0, 9, 9]);
    const r = cropRgba(rgbaFrom(2, 2, () => [1, 2, 3, 255]), { x: 1, y: 1, width: 2, height: 2 });
    expect(Array.from(r.data.slice(0, 4))).toEqual([1, 2, 3, 255]);
    expect(Array.from(r.data.slice(4, 8))).toEqual([0, 0, 0, 0]);
    const f = cropFloat(floatFrom(2, 2, () => 5), { x: 1, y: 0, width: 2, height: 1 });
    expect(f.data[0]).toBe(5);
    expect(Number.isNaN(f.data[1])).toBe(true);
  });
  it('fully outside / empty rect', () => {
    const g = grayFrom(2, 2, () => 9);
    expect(Array.from(cropGray(g, { x: 10, y: 10, width: 2, height: 1 }).data)).toEqual([0, 0]);
    expect(cropGray(g, { x: 0, y: 0, width: 0, height: 0 }).data.length).toBe(0);
  });
});
