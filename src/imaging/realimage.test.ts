/**
 * Real-photo validation harness (skipped unless RESTAGE_REAL_DIR points at a directory prepared by
 * tools/prep_real.py). Runs liftObject + inpaint on a real room photo with a sloppy coarse mask,
 * prints timings and writes raw outputs that `prep_real.py render` turns into PNGs.
 *
 *   python3 src/imaging/tools/prep_real.py prep tests/fixtures $DIR
 *   RESTAGE_REAL_DIR=$DIR npx vitest run src/imaging/realimage
 *   python3 src/imaging/tools/prep_real.py render $DIR
 */
import { describe, it, expect } from 'vitest';
import type { RgbaImage, GrayImage } from '../core/types';
import { liftObject, refineAlpha, inpaint, cropRgba, cropGray, dilate, maskBounds, resizeRgba, resizeGray } from './index';

const proc = (globalThis as any).process;
const DIR: string | undefined = proc?.env?.RESTAGE_REAL_DIR;
const fs = DIR ? proc.getBuiltinModule('node:fs') : null;

function colHas(m: GrayImage, x: number, y0: number, y1: number): boolean {
  for (let y = y0; y <= y1; y++) if (m.data[y * m.width + x]) return true;
  return false;
}

function time<T>(label: string, fn: () => T, log: string[]): T {
  const t0 = performance.now();
  const r = fn();
  const ms = performance.now() - t0;
  log.push(`${label}: ${ms.toFixed(0)} ms`);
  return r;
}

describe.skipIf(!DIR)('real image', () => {
  it('lifts and removes objects', () => {
    const meta = JSON.parse(fs.readFileSync(`${DIR}/meta.json`, 'utf8'));
    const outputs: any[] = [];
    const log: string[] = [];
    const save = (name: string, data: Uint8Array | Uint8ClampedArray, width: number, height: number, channels: number, composite = false) => {
      fs.writeFileSync(`${DIR}/${name}.bin`, data);
      outputs.push({ name, file: `${name}.bin`, width, height, channels, composite });
    };
    for (const name of Object.keys(meta)) {
      const m = meta[name];
      const rgba: RgbaImage = {
        width: m.width,
        height: m.height,
        data: new Uint8ClampedArray(fs.readFileSync(`${DIR}/${m.image}.rgba.bin`)),
      };
      const coarse: GrayImage = { width: m.width, height: m.height, data: new Uint8Array(fs.readFileSync(`${DIR}/${name}.mask.bin`)) };
      expect(rgba.data.length).toBe(m.width * m.height * 4);

      // warm-up (JIT) then timed runs
      liftObject(rgba, coarse);
      const lifted = time(`${name} liftObject full image ${m.width}x${m.height}`, () => liftObject(rgba, coarse), log);
      const alphaFull = time(`${name} refineAlpha full image`, () => refineAlpha(rgba, coarse), log);
      save(`${name}_cutout`, lifted.cutout.data, lifted.cutout.width, lifted.cutout.height, 4, true);
      save(`${name}_alpha`, lifted.alpha.data, lifted.alpha.width, lifted.alpha.height, 1);
      log.push(`${name} rect ${JSON.stringify(lifted.rect)}`);

      // removal: mask = refined alpha (anything not fully transparent), slightly grown for shadows/fringe
      const rm: GrayImage = { width: m.width, height: m.height, data: new Uint8Array(alphaFull.data.length) };
      for (let i = 0; i < rm.data.length; i++) rm.data[i] = alphaFull.data[i] > 8 ? 255 : 0;
      // + contact shadow: extend the mask a little downward (what an app would do for floor-standing objects)
      const grown = dilate(rm, 3);
      const rmask: GrayImage = { width: m.width, height: m.height, data: new Uint8Array(grown.data) };
      const SH = Math.round(lifted.rect.height * 0.08);
      for (let y = m.height - 1; y >= SH; y--) {
        for (let x = 0; x < m.width; x++) {
          if (grown.data[(y - SH) * m.width + x]) rmask.data[y * m.width + x] = 255;
        }
      }
      for (let y = 1; y < m.height; y++) {
        for (let x = 0; x < m.width; x++) {
          // fill the vertical gap between the object and its shifted copy
          if (!rmask.data[y * m.width + x] && rmask.data[(y - 1) * m.width + x] && y - SH >= 0 && colHas(grown, x, y - SH, y)) rmask.data[y * m.width + x] = 255;
        }
      }
      inpaint(rgba, rmask);
      const filled = time(`${name} inpaint full image`, () => inpaint(rgba, rmask), log);
      const b = maskBounds(rmask)!;
      const pad = 140;
      const view = {
        x: Math.max(0, b.x - pad),
        y: Math.max(0, b.y - pad),
        width: Math.min(m.width, b.x + b.width + pad) - Math.max(0, b.x - pad),
        height: Math.min(m.height, b.y + b.height + pad) - Math.max(0, b.y - pad),
      };
      const v = cropRgba(filled, view);
      save(`${name}_inpaint`, v.data, v.width, v.height, 4);
      const v0 = cropRgba(rgba, view);
      save(`${name}_before`, v0.data, v0.width, v0.height, 4);
      save(`${name}_inpaint_full`, filled.data, filled.width, filled.height, 4);
      if (m.guide) {
        const guide = new Uint8Array(fs.readFileSync(`${DIR}/${name}.guide.bin`));
        const g = time(`${name} inpaint full image with floor/other guide`, () => inpaint(rgba, rmask, { guide }), log);
        const vg = cropRgba(g, view);
        save(`${name}_inpaint_guided`, vg.data, vg.width, vg.height, 4);
      }
    }
    // ---- ~1 MP benchmark: the ottoman neighbourhood upscaled so the object fills a 1 MP crop ----
    {
      const m = meta.ottoman;
      const rgba: RgbaImage = { width: m.width, height: m.height, data: new Uint8ClampedArray(fs.readFileSync(`${DIR}/${m.image}.rgba.bin`)) };
      const coarse: GrayImage = { width: m.width, height: m.height, data: new Uint8Array(fs.readFileSync(`${DIR}/ottoman.mask.bin`)) };
      const r = { x: 700, y: 640, width: 400, height: 270 };
      const big = resizeRgba(cropRgba(rgba, r), 1240, 837);
      const bigMask = resizeGray(cropGray(coarse, r), 1240, 837);
      refineAlpha(big, bigMask);
      const al = time('1MP (1240x837, object fills crop) refineAlpha', () => refineAlpha(big, bigMask), log);
      time('1MP liftObject', () => liftObject(big, bigMask), log);
      const hole = dilate(al, 3);
      time('1MP inpaint (hole ' + maskBounds(hole)!.width + 'x' + maskBounds(hole)!.height + ', default maxSize)', () => inpaint(big, hole), log);
      const r6 = { x: 600, y: 480, width: 600, height: 520 };
      const c6 = cropRgba(rgba, r6);
      const m6 = dilate(cropGray(coarse, r6), 4);
      time('600x520 crop inpaint (hole ' + maskBounds(m6)!.width + 'x' + maskBounds(m6)!.height + ')', () => inpaint(c6, m6), log);
    }
    fs.writeFileSync(`${DIR}/outputs.json`, JSON.stringify(outputs));
    fs.writeFileSync(`${DIR}/timings.txt`, log.join('\n') + '\n');
    console.log(log.join('\n'));
  }, 120000);
});
