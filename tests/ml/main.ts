/**
 * Standalone test page for src/ml. Driven by tests/ml/run.mjs (Playwright) through `window.mlTest`.
 * URL params: device=wasm|webgpu, depth=fp32|fp16|q8, segEnc=..., segDec=..., matte=..., threads=N
 */
import { MlClient, type MlProgress, type SegPoint } from '../../src/ml/client';
import type { GrayImage, RawDepth } from '../../src/core/types';

const q = new URLSearchParams(location.search);
const logEl = document.getElementById('log')!;
const log = (s: string) => { logEl.textContent += '\n' + s; console.log(s); };

const progress: MlProgress[] = [];
function makeClient() {
  return new MlClient({
    onProgress: (p) => { progress.push(p); },
    worker: {
      forceDevice: (q.get('device') as any) || undefined,
      matteWasmFallback: q.get('matteFallback') ? JSON.parse(q.get('matteFallback')!) : undefined,
      debugFailWebGpu: (q.get('debugFail') as any) || undefined,
      debugFailOn: (q.get('debugFailOn') as any) || undefined,
      forceRuntime: (q.get('runtime') as any) || undefined,
      wasmThreads: q.get('threads') ? Number(q.get('threads')) : undefined,
      dtype: {
        depth: (q.get('depth') as any) || undefined,
        segmentEncoder: (q.get('segEnc') as any) || undefined,
        segmentDecoder: (q.get('segDec') as any) || undefined,
        matte: (q.get('matte') as any) || undefined,
      },
    },
  });
}
let ml = makeClient();

async function loadBitmap(name: string, crop?: { x: number; y: number; width: number; height: number }) {
  const blob = await (await fetch(`/tests/fixtures/${name}`)).blob();
  return crop
    ? createImageBitmap(blob, crop.x, crop.y, crop.width, crop.height)
    : createImageBitmap(blob);
}

function canvasOf(w: number, h: number) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return { c, ctx: c.getContext('2d')! };
}

function depthPng(d: RawDepth): string {
  let min = Infinity, max = -Infinity;
  for (const v of d.data) { if (v < min) min = v; if (v > max) max = v; }
  const { c, ctx } = canvasOf(d.width, d.height);
  const id = ctx.createImageData(d.width, d.height);
  for (let i = 0; i < d.data.length; i++) {
    const g = Math.round(((d.data[i] - min) / (max - min)) * 255);
    id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = g;
    id.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  return c.toDataURL('image/png');
}

/** Image dimmed outside the mask, tinted inside, with prompt points drawn. Downscaled to maxW. */
function overlayPng(bmp: ImageBitmap, mask: GrayImage, points: SegPoint[], maxW = 900): string {
  const s = Math.min(1, maxW / bmp.width);
  const w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  const { c, ctx } = canvasOf(w, h);
  ctx.drawImage(bmp, 0, 0, w, h);
  const id = ctx.getImageData(0, 0, w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const mx = Math.min(mask.width - 1, Math.floor(((x + 0.5) / w) * mask.width));
      const my = Math.min(mask.height - 1, Math.floor(((y + 0.5) / h) * mask.height));
      const a = mask.data[my * mask.width + mx] / 255;
      const i = (y * w + x) * 4;
      const dim = 0.3 + 0.7 * a;
      id.data[i] = id.data[i] * dim;
      id.data[i + 1] = id.data[i + 1] * dim + 60 * a;
      id.data[i + 2] = id.data[i + 2] * dim;
    }
  }
  ctx.putImageData(id, 0, 0);
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x * s, p.y * s, 7, 0, Math.PI * 2);
    ctx.fillStyle = p.label ? '#00e0ff' : '#ff2020';
    ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  }
  return c.toDataURL('image/png');
}

function maskPng(mask: GrayImage, maxW = 900): string {
  const { c, ctx } = canvasOf(mask.width, mask.height);
  const id = ctx.createImageData(mask.width, mask.height);
  for (let i = 0; i < mask.data.length; i++) {
    id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = mask.data[i];
    id.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  if (mask.width <= maxW) return c.toDataURL('image/png');
  const s = maxW / mask.width;
  const o = canvasOf(Math.round(mask.width * s), Math.round(mask.height * s));
  o.ctx.drawImage(c, 0, 0, o.c.width, o.c.height);
  return o.c.toDataURL('image/png');
}

function maskStats(mask: GrayImage) {
  let on = 0, soft = 0, x0 = mask.width, y0 = mask.height, x1 = -1, y1 = -1;
  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      const v = mask.data[y * mask.width + x];
      if (v > 127) {
        on++;
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
      if (v > 8 && v < 247) soft++;
    }
  }
  const n = mask.width * mask.height;
  return { area: on / n, softFraction: soft / n, bbox: [x0, y0, x1, y1] };
}
const at = (m: GrayImage, x: number, y: number) => m.data[Math.round(y) * m.width + Math.round(x)];

let segBitmap: ImageBitmap | null = null;

const api = {
  progress: () => progress.splice(0),
  backend: () => ml.backend(),
  preload: async (which: any[]) => { const t = performance.now(); await ml.preload(which); return performance.now() - t; },
  unload: (which: any[]) => ml.unload(which),

  async depth(name: string) {
    const bmp = await loadBitmap(name);
    const W = bmp.width, H = bmp.height;
    const t = performance.now();
    const d = await ml.estimateDepth(bmp);
    const ms = performance.now() - t;
    let finite = true, min = Infinity, max = -Infinity;
    for (const v of d.data) { if (!Number.isFinite(v)) finite = false; if (v < min) min = v; if (v > max) max = v; }
    const mean = (x0: number, y0: number, x1: number, y1: number) => {
      let s = 0, n = 0;
      for (let y = Math.floor(y0 * d.height); y < y1 * d.height; y++)
        for (let x = Math.floor(x0 * d.width); x < x1 * d.width; x++) { s += d.data[y * d.width + x]; n++; }
      return s / n;
    };
    return {
      ms, width: d.width, height: d.height, kind: d.kind, imageW: W, imageH: H, finite, min, max,
      bitmapDetached: bmp.width === 0,
      // bottom strip (floor, near) vs. a band in the upper-middle of the picture (far wall)
      bottomMean: mean(0.2, 0.9, 0.8, 1), upperMean: mean(0.3, 0.15, 0.7, 0.35),
      png: depthPng(d),
    };
  },

  async segSet(name: string) {
    segBitmap = await loadBitmap(name);
    const t = performance.now();
    const key = await ml.segmentSetImage(await createImageBitmap(segBitmap));
    return { key, ms: performance.now() - t, width: segBitmap.width, height: segBitmap.height };
  },

  async segPoints(points: SegPoint[], box?: any, probe: Array<[number, number]> = []) {
    const t = performance.now();
    const r = await ml.segmentPoints(points, box);
    const ms = performance.now() - t;
    return {
      ms, decodeMs: r.decodeMs, upsampleMs: r.upsampleMs, score: r.score, candidate: r.candidate, scores: r.scores, areas: r.areas,
      width: r.mask.width, height: r.mask.height, ...maskStats(r.mask),
      probes: probe.map(([x, y]) => at(r.mask, x, y)),
      png: overlayPng(segBitmap!, r.mask, points),
      maskPng: maskPng(r.mask),
    };
  },

  async matte(name: string, crop: { x: number; y: number; width: number; height: number }) {
    const bmp = await loadBitmap(name, crop);
    const keep = await createImageBitmap(bmp);
    // exercise the RgbaImage input path
    const { ctx } = canvasOf(bmp.width, bmp.height);
    ctx.drawImage(bmp, 0, 0);
    const id = ctx.getImageData(0, 0, bmp.width, bmp.height);
    const t = performance.now();
    const m = await ml.matte({ width: id.width, height: id.height, data: id.data });
    const ms = performance.now() - t;
    return {
      ms, width: m.width, height: m.height, inputW: crop.width, inputH: crop.height,
      callerKeepsRgba: id.data.length === crop.width * crop.height * 4,
      ...maskStats(m), png: overlayPng(keep, m, []), maskPng: maskPng(m),
    };
  },

  /** Error handling: each of these must reject with a message, and the worker must keep working. */
  async errors() {
    const out: Record<string, string> = {};
    const fresh = makeClient();
    try { await fresh.segmentPoints([{ x: 1, y: 1, label: 1 }]); out.noImage = 'NO ERROR'; }
    catch (e) { out.noImage = (e as Error).message; }
    try { await fresh.estimateDepth({ width: 10, height: 10, data: new Uint8ClampedArray(7) }); out.badImage = 'NO ERROR'; }
    catch (e) { out.badImage = (e as Error).message; }
    try { await fresh.segmentPoints([]); out.noPoints = 'NO ERROR'; }
    catch (e) { out.noPoints = (e as Error).message; }
    out.aliveAfter = JSON.stringify(await fresh.backend());
    const p = fresh.backend();
    fresh.dispose();
    try { await p; out.disposed = 'resolved before dispose'; } catch (e) { out.disposed = (e as Error).message; }
    try { await fresh.backend(); out.afterDispose = 'NO ERROR'; } catch (e) { out.afterDispose = (e as Error).message; }
    return out;
  },
};

(window as any).mlTest = api;
log('ready');
