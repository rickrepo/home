import { describe, it, expect } from 'vitest';
import { refineAlpha, decontaminate, liftObject, maskArea, maskBounds } from './index';
import { rgbaFrom, grayFrom, noise } from './testutil';

/** anti-aliased coverage of a disc at pixel (x,y) via 4x4 supersampling */
function discCov(x: number, y: number, cx: number, cy: number, r: number): number {
  let c = 0;
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    const dx = x + (i + 0.5) / 4 - cx;
    const dy = y + (j + 0.5) / 4 - cy;
    if (dx * dx + dy * dy <= r * r) c++;
  }
  return c / 16;
}

const W = 160;
const H = 140;
const FG: [number, number, number] = [190, 60, 40];
function scene(bg: (x: number, y: number) => [number, number, number]) {
  const truth = new Float32Array(W * H);
  const img = rgbaFrom(W, H, (x, y) => {
    const a = discCov(x, y, 80, 70, 40);
    truth[y * W + x] = a;
    const b = bg(x, y);
    const n = (noise(x, y, 3) - 0.5) * 6;
    return [FG[0] * a + b[0] * (1 - a) + n, FG[1] * a + b[1] * (1 - a) + n, FG[2] * a + b[2] * (1 - a) + n];
  });
  return { img, truth };
}

describe('refineAlpha', () => {
  it('snaps a sloppy mask to the true edge (plain background)', () => {
    const { img, truth } = scene(() => [40, 90, 200]);
    // coarse: shifted by (2,-1) and 1px too large -> up to ~3.2px off (default band tolerates +-4)
    const coarse = grayFrom(W, H, (x, y) => ((x - 82) ** 2 + (y - 69) ** 2 <= 41 * 41 ? 255 : 0));
    const alpha = refineAlpha(img, coarse);
    let err = 0;
    let coarseErr = 0;
    let wrong = 0;
    for (let i = 0; i < W * H; i++) {
      err += Math.abs(alpha.data[i] / 255 - truth[i]);
      coarseErr += Math.abs(coarse.data[i] / 255 - truth[i]);
      if (Math.abs(alpha.data[i] / 255 - truth[i]) > 0.5) wrong++;
    }
    expect(err).toBeLessThan(coarseErr * 0.12);
    expect(err / (W * H)).toBeLessThan(0.003);
    expect(wrong).toBeLessThan(12);
    // interior / exterior are exact
    expect(alpha.data[70 * W + 80]).toBe(255);
    expect(alpha.data[5 * W + 5]).toBe(0);
    // there is a soft (anti-aliased) rim, but it is thin
    let soft = 0;
    for (let i = 0; i < W * H; i++) if (alpha.data[i] > 10 && alpha.data[i] < 245) soft++;
    expect(soft).toBeGreaterThan(40);
    expect(soft).toBeLessThan(2 * Math.PI * 40 * 3);
  });

  it('works on a textured background and with a soft coarse mask', () => {
    const { img, truth } = scene((x, y) => {
      const v = 120 + 70 * (noise(x >> 1, y >> 1, 9) - 0.5);
      return [v * 0.9, v, v * 0.8];
    });
    const coarse = grayFrom(W, H, (x, y) => {
      const d = Math.sqrt((x - 78) ** 2 + (y - 72) ** 2);
      return Math.max(0, Math.min(255, 128 + (41 - d) * 30));
    });
    const alpha = refineAlpha(img, coarse);
    let wrong = 0;
    for (let i = 0; i < W * H; i++) if (Math.abs(alpha.data[i] / 255 - truth[i]) > 0.5) wrong++;
    expect(wrong).toBeLessThan(60);
  });

  it('keeps thin structures (legs) and the gap between them', () => {
    const w = 140, h = 150;
    const isObj = (x: number, y: number) =>
      (x >= 30 && x < 110 && y >= 20 && y < 70) || // seat
      (((x >= 36 && x < 40) || (x >= 100 && x < 104)) && y >= 70 && y < 130); // two 4px legs
    const img = rgbaFrom(w, h, (x, y) => {
      const n = (noise(x, y, 1) - 0.5) * 10;
      return isObj(x, y) ? [60 + n, 40 + n, 30 + n] : [200 + n, 190 + n, 170 + n];
    });
    // coarse: everything grown by ~1.5px and shifted right by 1
    const coarse = grayFrom(w, h, (x, y) => {
      for (let dy = -1; dy <= 1; dy++) for (let dx = -2; dx <= 1; dx++) if (isObj(x + dx - 1 + 1, y + dy)) return 255;
      return 0;
    });
    const alpha = refineAlpha(img, coarse);
    for (let y = 75; y < 125; y += 5) {
      expect(alpha.data[y * w + 37]).toBeGreaterThan(200);
      expect(alpha.data[y * w + 38]).toBeGreaterThan(200);
      expect(alpha.data[y * w + 101]).toBeGreaterThan(200);
      expect(alpha.data[y * w + 70]).toBe(0); // between the legs
      expect(alpha.data[y * w + 46]).toBeLessThan(40); // just beside a leg
      expect(alpha.data[y * w + 30]).toBeLessThan(40);
    }
    let wrong = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if ((alpha.data[y * w + x] >= 128) !== isObj(x, y)) wrong++;
    expect(wrong).toBeLessThan(60);
  });

  it('removes specks of the coarse mask that look like background', () => {
    const { img } = scene(() => [40, 90, 200]);
    const coarse = grayFrom(W, H, (x, y) => ((x - 80) ** 2 + (y - 70) ** 2 <= 40 * 40 || (x >= 8 && x < 10 && y >= 8 && y < 10) ? 255 : 0));
    const alpha = refineAlpha(img, coarse);
    for (let y = 4; y < 14; y++) for (let x = 4; x < 14; x++) expect(alpha.data[y * W + x]).toBe(0);
  });

  it('edge cases: empty, full, 1px, object touching the border, size mismatch', () => {
    const { img } = scene(() => [40, 90, 200]);
    expect(maskArea(refineAlpha(img, grayFrom(W, H, () => 0)), 1)).toBe(0);
    expect(maskArea(refineAlpha(img, grayFrom(W, H, () => 255)), 255)).toBe(W * H);
    const one = rgbaFrom(1, 1, () => [1, 2, 3]);
    expect(refineAlpha(one, grayFrom(1, 1, () => 255)).data[0]).toBe(255);
    expect(refineAlpha(one, grayFrom(1, 1, () => 0)).data[0]).toBe(0);
    expect(() => refineAlpha(img, grayFrom(3, 3, () => 0))).toThrow();
    // left half object, touching three borders
    const half = rgbaFrom(60, 40, (x) => (x < 30 ? [200, 50, 50] : [20, 30, 40]));
    const a = refineAlpha(half, grayFrom(60, 40, (x) => (x < 33 ? 255 : 0)));
    for (let y = 0; y < 40; y++) {
      expect(a.data[y * 60]).toBe(255);
      expect(a.data[y * 60 + 28]).toBe(255);
      expect(a.data[y * 60 + 31]).toBeLessThan(30);
      expect(a.data[y * 60 + 59]).toBe(0);
    }
  });

  it('respects the band option and is deterministic', () => {
    const { img } = scene(() => [40, 90, 200]);
    const coarse = grayFrom(W, H, (x, y) => ((x - 88) ** 2 + (y - 70) ** 2 <= 40 * 40 ? 255 : 0)); // 8px off
    const narrow = refineAlpha(img, coarse, { band: 4 });
    const wide = refineAlpha(img, coarse, { band: 24 });
    const errOf = (a: Uint8Array) => {
      let e = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const t = (x - 80) ** 2 + (y - 70) ** 2 <= 40 * 40;
        if ((a[y * W + x] >= 128) !== t) e++;
      }
      return e;
    };
    expect(errOf(wide.data)).toBeLessThan(errOf(narrow.data) * 0.2);
    expect(Array.from(refineAlpha(img, coarse, { band: 24 }).data)).toEqual(Array.from(wide.data));
  });
});

describe('decontaminate', () => {
  it('removes background colour from semi-transparent edge pixels', () => {
    // red object on green background with a 4px linear ramp
    const w = 40, h = 20;
    const aOf = (x: number) => Math.max(0, Math.min(1, (22 - x) / 4));
    const img = rgbaFrom(w, h, (x) => {
      const a = aOf(x);
      return [220 * a + 10 * (1 - a), 30 * a + 200 * (1 - a), 30];
    });
    const alpha = grayFrom(w, h, (x) => Math.round(aOf(x) * 255));
    const out = decontaminate(img, alpha);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        expect(out.data[i + 3]).toBe(alpha.data[y * w + x]);
        if (alpha.data[y * w + x] > 0) {
          expect(out.data[i]).toBeGreaterThan(190); // red stays red
          expect(out.data[i + 1]).toBeLessThan(70); // green spill gone
        }
      }
      // the naive result would have had a lot of green at alpha ~0.25
      expect(img.data[(y * w + 21) * 4 + 1]).toBeGreaterThan(120);
      // transparent neighbours carry extrapolated fg colour (for bilinear sampling), far ones are empty
      expect(out.data[(y * w + 23) * 4]).toBeGreaterThan(150);
    }
  });
  it('solid masks are copied verbatim; empty alpha gives an empty image', () => {
    const img = rgbaFrom(6, 6, (x, y) => [x * 40, y * 40, 7]);
    const alpha = grayFrom(6, 6, (x) => (x < 3 ? 255 : 0));
    const out = decontaminate(img, alpha);
    expect(Array.from(out.data.slice(0, 4))).toEqual([0, 0, 7, 255]);
    expect(out.data[(2 * 6 + 5) * 4 + 3]).toBe(0);
    const none = decontaminate(img, grayFrom(6, 6, () => 0));
    expect(none.data.every((v) => v === 0)).toBe(true);
    const one = decontaminate(rgbaFrom(1, 1, () => [9, 8, 7]), grayFrom(1, 1, () => 128));
    expect(Array.from(one.data)).toEqual([9, 8, 7, 128]);
    expect(() => decontaminate(img, grayFrom(2, 2, () => 0))).toThrow();
  });
});

describe('liftObject', () => {
  it('returns a tight, padded, decontaminated cutout', () => {
    const { img } = scene(() => [40, 90, 200]);
    const coarse = grayFrom(W, H, (x, y) => ((x - 82) ** 2 + (y - 69) ** 2 <= 41 * 41 ? 255 : 0));
    const { cutout, alpha, rect } = liftObject(img, coarse, { pad: 3 });
    expect(cutout.width).toBe(rect.width);
    expect(cutout.height).toBe(rect.height);
    expect(alpha.width).toBe(rect.width);
    expect(alpha.data.length).toBe(rect.width * rect.height);
    // true bbox is x 40..119, y 30..109
    expect(Math.abs(rect.x - 37)).toBeLessThanOrEqual(1);
    expect(Math.abs(rect.y - 27)).toBeLessThanOrEqual(1);
    expect(Math.abs(rect.width - 86)).toBeLessThanOrEqual(2);
    expect(Math.abs(rect.height - 86)).toBeLessThanOrEqual(2);
    const b = maskBounds(alpha, 1)!;
    expect(b.x).toBe(3);
    expect(b.y).toBe(3);
    // no blue fringe anywhere on visible pixels; alpha channel matches
    for (let i = 0; i < rect.width * rect.height; i++) {
      expect(cutout.data[i * 4 + 3]).toBe(alpha.data[i]);
      if (alpha.data[i] > 20) expect(cutout.data[i * 4 + 2]).toBeLessThan(110);
    }
  });
  it('pad is clipped at the image border; empty selection gives a zero rect', () => {
    const half = rgbaFrom(60, 40, (x) => (x < 30 ? [200, 50, 50] : [20, 30, 40]));
    const r = liftObject(half, grayFrom(60, 40, (x) => (x < 32 ? 255 : 0)), { pad: 10 });
    expect(r.rect.x).toBe(0);
    expect(r.rect.y).toBe(0);
    expect(r.rect.height).toBe(40);
    expect(r.rect.width).toBeLessThanOrEqual(42);
    const e = liftObject(half, grayFrom(60, 40, () => 0));
    expect(e.rect).toEqual({ x: 0, y: 0, width: 0, height: 0 });
    expect(e.cutout.data.length).toBe(0);
  });
});
