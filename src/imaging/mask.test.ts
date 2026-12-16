import { describe, it, expect } from 'vitest';
import { dilate, erode, blurGray, largestComponent, fillHoles, maskBounds, maskArea, edtSq, boxBlur, pushPull } from './index';
import { grayFrom } from './testutil';

describe('edtSq / boxBlur / pushPull', () => {
  it('edt matches brute force', () => {
    const w = 23, h = 17;
    const on = new Uint8Array(w * h);
    for (const [x, y] of [[3, 4], [20, 2], [11, 15], [12, 15]]) on[y * w + x] = 1;
    const d = edtSq(on, w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let best = Infinity;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (on[j * w + i]) best = Math.min(best, (i - x) ** 2 + (j - y) ** 2);
      expect(d[y * w + x]).toBe(best);
    }
  });
  it('edt with no features is huge, 1px image works', () => {
    expect(edtSq(new Uint8Array(4), 2, 2)[0]).toBeGreaterThan(1e9);
    expect(edtSq(new Uint8Array([1]), 1, 1)[0]).toBe(0);
  });
  it('box blur preserves constants (borders renormalised) and matches brute force', () => {
    const w = 9, h = 6;
    const c = boxBlur(new Float32Array(w * h).fill(3), w, h, 2);
    expect(Array.from(c).every((v) => Math.abs(v - 3) < 1e-5)).toBe(true);
    const src = new Float32Array(w * h).map((_, i) => (i * 37) % 11);
    const out = boxBlur(src, w, h, 2);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let j = Math.max(0, y - 2); j <= Math.min(h - 1, y + 2); j++) for (let i = Math.max(0, x - 2); i <= Math.min(w - 1, x + 2); i++) { s += src[j * w + i]; n++; }
      expect(out[y * w + x]).toBeCloseTo(s / n, 4);
    }
    // radius larger than the image
    const big = boxBlur(src, w, h, 50);
    const mean = src.reduce((p, v) => p + v, 0) / src.length;
    expect(big[0]).toBeCloseTo(mean, 4);
  });
  it('push-pull fills unknowns smoothly and keeps knowns', () => {
    const w = 16, h = 16;
    const v = new Float32Array(w * h);
    const wt = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const known = x < 4 || x >= 12;
      wt[y * w + x] = known ? 1 : 0;
      v[y * w + x] = known ? (x < 4 ? 10 : 30) : 0;
    }
    pushPull([v], wt, w, h, 2);
    expect(v[5 * w + 1]).toBe(10);
    expect(v[5 * w + 14]).toBe(30);
    for (let x = 4; x < 12; x++) {
      expect(v[8 * w + x]).toBeGreaterThanOrEqual(10 - 1e-3);
      expect(v[8 * w + x]).toBeLessThanOrEqual(30 + 1e-3);
    }
    expect(v[8 * w + 5]).toBeLessThan(v[8 * w + 10]);
  });
});

describe('morphology', () => {
  it('dilate grows a point into a disc; erode undoes it', () => {
    const m = grayFrom(21, 21, (x, y) => (x === 10 && y === 10 ? 255 : 0));
    const d = dilate(m, 3);
    for (let y = 0; y < 21; y++) for (let x = 0; x < 21; x++) {
      expect(d.data[y * 21 + x]).toBe((x - 10) ** 2 + (y - 10) ** 2 <= 9 ? 255 : 0);
    }
    const e = erode(d, 3);
    expect(maskArea(e)).toBe(1);
    expect(e.data[10 * 21 + 10]).toBe(255);
  });
  it('erode shrinks a square; borders count as on', () => {
    const m = grayFrom(20, 20, (x, y) => (x >= 4 && x < 16 && y >= 4 && y < 16 ? 255 : 0));
    const e = erode(m, 2);
    expect(maskBounds(e)).toEqual({ x: 6, y: 6, width: 8, height: 8 });
    const full = grayFrom(8, 8, () => 255);
    expect(maskArea(erode(full, 3))).toBe(64);
    const half = grayFrom(8, 8, (x) => (x < 4 ? 255 : 0));
    expect(maskBounds(erode(half, 2))).toEqual({ x: 0, y: 0, width: 2, height: 8 });
  });
  it('edge cases: radius 0, empty, full, 1px', () => {
    const soft = grayFrom(3, 1, (x) => [0, 127, 128][x]);
    expect(Array.from(dilate(soft, 0).data)).toEqual([0, 0, 255]);
    expect(Array.from(erode(soft, 0).data)).toEqual([0, 0, 255]);
    const empty = grayFrom(5, 5, () => 0);
    expect(maskArea(dilate(empty, 4))).toBe(0);
    expect(maskArea(erode(empty, 4))).toBe(0);
    expect(dilate(grayFrom(1, 1, () => 255), 2).data[0]).toBe(255);
    expect(erode(grayFrom(1, 1, () => 255), 2).data[0]).toBe(255);
    expect(dilate(grayFrom(0, 0, () => 0), 2).data.length).toBe(0);
  });
  it('large radius is still exact', () => {
    const m = grayFrom(64, 64, (x, y) => (x === 0 && y === 0 ? 255 : 0));
    const d = dilate(m, 40);
    expect(d.data[0 * 64 + 40]).toBe(255);
    expect(d.data[0 * 64 + 41]).toBe(0);
    expect(d.data[30 * 64 + 30]).toBe(0); // 42.4 away
    expect(d.data[28 * 64 + 28]).toBe(255); // 39.6 away
  });
});

describe('blurGray', () => {
  it('keeps flat masks, preserves mass, has the stated support', () => {
    expect(blurGray(grayFrom(7, 7, () => 255), 3).data.every((v) => v === 255)).toBe(true);
    const m = grayFrom(31, 31, (x, y) => (x === 15 && y === 15 ? 255 : 0));
    const b = blurGray(m, 6);
    expect(b.data[15 * 31 + 15]).toBeGreaterThan(b.data[15 * 31 + 17]);
    expect(b.data[15 * 31 + 22]).toBe(0); // beyond the radius
    const step = grayFrom(40, 5, (x) => (x < 20 ? 0 : 255));
    const bs = blurGray(step, 4);
    expect(bs.data[2 * 40 + 10]).toBe(0);
    expect(bs.data[2 * 40 + 30]).toBe(255);
    expect(Math.abs(bs.data[2 * 40 + 19] + bs.data[2 * 40 + 20] - 255)).toBeLessThanOrEqual(2);
    for (let x = 1; x < 40; x++) expect(bs.data[2 * 40 + x]).toBeGreaterThanOrEqual(bs.data[2 * 40 + x - 1]);
  });
  it('radius 0 and 1px', () => {
    const m = grayFrom(3, 3, (x, y) => x * 40 + y);
    expect(Array.from(blurGray(m, 0).data)).toEqual(Array.from(m.data));
    expect(blurGray(grayFrom(1, 1, () => 200), 5).data[0]).toBe(200);
  });
});

describe('components', () => {
  const two = grayFrom(12, 6, (x, y) => (x < 5 && y < 5 ? 255 : x >= 8 && y < 2 ? 200 : 0));
  it('largestComponent keeps the biggest blob and its values', () => {
    const l = largestComponent(two);
    expect(maskArea(l)).toBe(25);
    expect(l.data[0 * 12 + 9]).toBe(0);
  });
  it('keepWithin keeps other big-enough blobs', () => {
    expect(maskArea(largestComponent(two, { keepWithin: 0.3 }))).toBe(33); // 8 >= 0.3*25
    expect(maskArea(largestComponent(two, { keepWithin: 0.5 }))).toBe(25);
    expect(largestComponent(two, { keepWithin: 0.3 }).data[9]).toBe(200);
  });
  it('8-connectivity, empty, full, 1px', () => {
    const diag = grayFrom(3, 3, (x, y) => (x === y ? 255 : 0));
    expect(maskArea(largestComponent(diag))).toBe(3);
    expect(maskArea(largestComponent(grayFrom(4, 4, () => 0)))).toBe(0);
    expect(maskArea(largestComponent(grayFrom(4, 4, () => 255)))).toBe(16);
    expect(largestComponent(grayFrom(1, 1, () => 255)).data[0]).toBe(255);
  });
  it('fillHoles fills enclosed background only', () => {
    const ring = grayFrom(9, 9, (x, y) => {
      const b = x >= 1 && x <= 7 && y >= 1 && y <= 7;
      const inner = x >= 3 && x <= 5 && y >= 3 && y <= 5;
      return b && !inner ? 255 : 0;
    });
    const f = fillHoles(ring);
    expect(maskArea(f)).toBe(49);
    expect(f.data[0]).toBe(0);
    expect(maskArea(fillHoles(ring, 8))).toBe(40); // hole of 9 px is too big
    expect(maskArea(fillHoles(ring, 9))).toBe(49);
  });
  it('fillHoles: a bay open to the border (or only diagonally closed) is not a hole', () => {
    const bay = grayFrom(5, 5, (x, y) => (y === 0 ? 0 : x === 0 || x === 4 || y === 4 ? 255 : 0));
    expect(maskArea(fillHoles(bay))).toBe(maskArea(bay));
    expect(maskArea(fillHoles(grayFrom(3, 3, () => 0)))).toBe(0);
    expect(maskArea(fillHoles(grayFrom(3, 3, () => 255)))).toBe(9);
  });
  it('bounds and area', () => {
    expect(maskBounds(grayFrom(5, 5, () => 0))).toBeNull();
    expect(maskBounds(two)).toEqual({ x: 0, y: 0, width: 12, height: 5 });
    expect(maskBounds(two, 201)).toEqual({ x: 0, y: 0, width: 5, height: 5 });
    expect(maskArea(two)).toBe(33);
    expect(maskArea(two, 201)).toBe(25);
    expect(maskBounds(grayFrom(1, 1, () => 255))).toEqual({ x: 0, y: 0, width: 1, height: 1 });
  });
});
