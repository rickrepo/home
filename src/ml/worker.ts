/// <reference lib="webworker" />
/**
 * Restage ML worker: hosts Depth Anything V2, SlimSAM and BiRefNet-lite via transformers.js
 * (ONNX Runtime Web). One job at a time (single queue) to keep peak memory low on phones.
 *
 * Talk to it through src/ml/client.ts.
 */
import {
  env,
  AutoModel,
  AutoModelForDepthEstimation,
  AutoProcessor,
  RawImage,
  SamModel,
  Tensor,
} from '@huggingface/transformers';
// ONNX Runtime's wasm runtime, emitted by Vite as local assets (no CDN at runtime).
// transformers.js 4.x imports `onnxruntime-web/webgpu`, whose runtime is the "asyncify" build
// (needed for the WebGPU EP). The plain build is ~half the size and is enough for CPU-only use.
import ortAsyncifyWasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import ortAsyncifyMjs from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import ortPlainWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortPlainMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';

import type { GrayImage, RawDepth } from '../core/types';
import { ML_MODELS, type DtypeByBackend, type MlDtype, type MlModelKey } from './models';
import { candidateStats, clipAlphaToBox, fitSize, selectCandidate, upsampleLogitsToAlpha } from './imageops';
import type {
  MlBackendInfo, MlImage, MlProgress, MlRequest, MlRequestEnvelope, MlResponse, MlRestartRequest,
  MlRestore, MlWorkerOptions, SegBox, SegPoint, SegResult, SegSnapshot,
} from './protocol';

declare const self: DedicatedWorkerGlobalScope;

/* ------------------------------------------------------------------ */
/* Environment                                                         */
/* ------------------------------------------------------------------ */

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;

const post = (msg: MlResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

let options: MlWorkerOptions = {};
let backendInfo: MlBackendInfo | null = null;
let backendPromise: Promise<MlBackendInfo> | null = null;
/** Set when this worker replaces one whose WebGPU backend failed. */
let restore: MlRestore | null = null;
/** maxStorageBuffersPerShaderStage of the WebGPU adapter (0 = no adapter). */
let gpuStorageBuffers = 0;

/** Thrown when WebGPU failed: the client replaces this worker with a WASM-only one and retries. */
class WebGpuFailure extends Error {}

function configureOrtRuntime(asyncify: boolean) {
  const wasm = (env.backends.onnx as any).wasm;
  const abs = (u: string) => new URL(u, self.location.href).href;
  wasm.wasmPaths = asyncify
    ? { mjs: abs(ortAsyncifyMjs), wasm: abs(ortAsyncifyWasm) }
    : { mjs: abs(ortPlainMjs), wasm: abs(ortPlainWasm) };
  wasm.proxy = false; // we already are in a worker
  if (!self.crossOriginIsolated) wasm.numThreads = 1;
  else if (options.wasmThreads) wasm.numThreads = options.wasmThreads;
  else wasm.numThreads = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
}

async function detectBackend(): Promise<MlBackendInfo> {
  let info: MlBackendInfo = { device: 'wasm', fp16: false };
  let adapter: GPUAdapter | null = null;
  let why = '';
  const gpu = (navigator as any).gpu as GPU | undefined;
  if (!gpu) {
    why = 'WebGPU not available in this browser; using WASM (CPU)';
  } else {
    try {
      adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) why = 'No WebGPU adapter; using WASM (CPU)';
      else gpuStorageBuffers = adapter.limits?.maxStorageBuffersPerShaderStage ?? 0;
    } catch (e) {
      why = `WebGPU adapter request failed (${errText(e)}); using WASM (CPU)`;
    }
  }
  if (restore) info.note = `WebGPU failed, fell back to WASM (CPU): ${restore.reason}`.slice(0, 300);
  else if (options.forceDevice === 'wasm') info.note = 'WASM forced by options';
  else if (adapter) info = { device: 'webgpu', fp16: adapter.features.has('shader-f16') };
  else info.note = why;
  // The ORT runtime flavour is fixed once it initialises. Use the asyncify build whenever the
  // browser has WebGPU (also after a fallback, so a restarted worker needs no new download) and
  // the half-size plain build on browsers without WebGPU.
  configureOrtRuntime(options.forceRuntime ? options.forceRuntime === 'asyncify' : !!adapter);
  if (info.device === 'wasm' && !self.crossOriginIsolated) {
    info.note = `${info.note ? info.note + '; ' : ''}single-threaded (page is not cross-origin isolated)`;
  }
  try { matteSpec(info); info.matteAvailable = true; } catch { info.matteAvailable = false; }
  backendInfo = info;
  return info;
}

function getBackend(): Promise<MlBackendInfo> {
  backendPromise ??= detectBackend();
  return backendPromise;
}

function pickDtype(table: DtypeByBackend, b: MlBackendInfo): MlDtype {
  return b.device === 'wasm' ? table.wasm : b.fp16 ? table.webgpuF16 : table.webgpu;
}

function errText(e: unknown): string {
  if (typeof e === 'number') return `ONNX Runtime WASM exception ${e} (most likely out of memory)`;
  if (e instanceof Error) return e.message || e.name;
  return String(e);
}

/* ------------------------------------------------------------------ */
/* Progress                                                            */
/* ------------------------------------------------------------------ */

function progressReporter(model: MlModelKey) {
  const files = new Map<string, { loaded: number; total: number }>();
  let last = 0;
  return (p: any) => {
    if (p?.status !== 'progress' || !p.file || !/\.onnx(_data)?$/.test(p.file)) return;
    files.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
    let loaded = 0, total = 0;
    for (const f of files.values()) { loaded += f.loaded; total += f.total; }
    const now = performance.now();
    if (now - last < 80 && loaded < total) return;
    last = now;
    post({ type: 'progress', progress: { stage: 'download', model, loaded, total } });
    // all bytes are in: what follows is session creation (can take seconds)
    if (total > 0 && loaded >= total) post({ type: 'progress', progress: { stage: 'init', model } });
  };
}
const stage = (s: MlProgress['stage'], model: MlModelKey) =>
  post({ type: 'progress', progress: { stage: s, model } });

/* ------------------------------------------------------------------ */
/* Model registry                                                      */
/* ------------------------------------------------------------------ */

interface Loaded { model: any; processor: any }
const loaded: Partial<Record<MlModelKey, Promise<Loaded>>> = {};

async function loadModel(key: MlModelKey): Promise<Loaded> {
  if (key !== 'depth' && key !== 'segment' && key !== 'matte') throw new Error(`ml: unknown model "${String(key)}"`);
  const existing = loaded[key];
  if (existing) return existing;
  const p = (async (): Promise<Loaded> => {
    const b = await getBackend();
    const progress_callback = progressReporter(key);
    console.debug(`[ml] loading ${key} on ${b.device}${b.fp16 ? ' (fp16)' : ''}`);
    const o = options.dtype ?? {};
    let model: any, id: string;
    if (key === 'depth') {
      id = ML_MODELS.depth.id;
      model = await AutoModelForDepthEstimation.from_pretrained(id, {
        device: b.device, dtype: o.depth ?? pickDtype(ML_MODELS.depth.dtype, b), progress_callback,
      } as any);
    } else if (key === 'segment') {
      id = ML_MODELS.segment.id;
      model = await SamModel.from_pretrained(id, {
        device: { vision_encoder: b.device, prompt_encoder_mask_decoder: 'wasm' },
        dtype: {
          vision_encoder: o.segmentEncoder ?? pickDtype(ML_MODELS.segment.encoderDtype, b),
          prompt_encoder_mask_decoder: o.segmentDecoder ?? ML_MODELS.segment.decoderDtype,
        },
        progress_callback,
      } as any);
    } else {
      const m = matteSpec(b);
      id = m.id;
      model = await AutoModel.from_pretrained(id, { device: b.device, dtype: m.dtype, progress_callback } as any);
    }
    const processor: any = await AutoProcessor.from_pretrained(id, {} as any);
    if (key === 'depth') {
      // We resize to the network resolution ourselves (see runDepth); the processor keeps doing
      // the model's own rescale + mean/std normalisation.
      (processor.image_processor ?? processor).do_resize = false;
    }
    return { model, processor };
  })();
  loaded[key] = p;
  p.catch(() => { if (loaded[key] === p) delete loaded[key]; });
  return p;
}

/** Which matte model to use on this backend (throws when none can run). */
function matteSpec(b: MlBackendInfo): { id: string; dtype: MlDtype; output: 'logits' | 'probability' } {
  const cfg = ML_MODELS.matte;
  if (b.device === 'webgpu') {
    if (gpuStorageBuffers < cfg.minStorageBuffers && !options.dtype?.matte) {
      throw new Error(
        `the HQ matte model is not supported by this GPU (needs ${cfg.minStorageBuffers} storage buffers per ` +
        `shader stage, the adapter offers ${gpuStorageBuffers}). Use the segmentation mask instead.`,
      );
    }
    return { id: cfg.id, dtype: options.dtype?.matte ?? pickDtype(cfg.dtype, b), output: cfg.output };
  }
  const fb = options.matteWasmFallback ?? cfg.wasmFallback;
  if (fb) return fb;
  if (options.dtype?.matte) return { id: cfg.id, dtype: options.dtype.matte, output: cfg.output };
  throw new Error(
    'the HQ matte model needs WebGPU, which is not available on this device ' +
    '(it does not fit in WASM memory). Use the segmentation mask instead.',
  );
}

async function unloadModel(key: MlModelKey) {
  const p = loaded[key];
  if (!p) return;
  delete loaded[key];
  try { await (await p).model.dispose(); } catch { /* already gone */ }
}

let debugFailed = false;

/**
 * Runs a job that may execute on the GPU. On failure the model is dropped (a failed session may
 * be unusable). If we were on WebGPU, the failure is reported as `WebGpuFailure`: the client then
 * replaces this worker by a WASM-only one and retries the job there. (Falling back inside the
 * same worker is not reliable: once the GPU device is lost, ONNX Runtime's WebGPU build fails even
 * for CPU sessions, and a fresh worker also gives the GPU / WASM memory back.)
 */
async function guarded<T>(key: MlModelKey, fn: () => Promise<T>, allowFallback = true): Promise<T> {
  try {
    if (options.debugFailWebGpu && allowFallback && !debugFailed && (!options.debugFailOn || options.debugFailOn === key) && (await getBackend()).device === 'webgpu') {
      debugFailed = true;
      await loadModel(key);
      if (options.debugFailWebGpu === 'throw') throw new Error('simulated WebGPU failure');
      const device: GPUDevice = await (env.backends.onnx as any).webgpu.device;
      device.destroy();
      console.debug('[ml] debug: destroyed the GPUDevice');
    }
    return await fn();
  } catch (e) {
    await unloadModel(key);
    const b = await getBackend();
    if (allowFallback && b.device === 'webgpu' && options.forceDevice !== 'webgpu') {
      console.warn('[ml] WebGPU job failed; requesting a WASM restart:', e);
      throw new WebGpuFailure(errText(e));
    }
    throw e;
  }
}

/* ------------------------------------------------------------------ */
/* Image helpers (OffscreenCanvas)                                     */
/* ------------------------------------------------------------------ */

function isBitmap(image: MlImage): image is ImageBitmap {
  return typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap;
}

function validateImage(image: MlImage) {
  if (!image || !(image.width > 0) || !(image.height > 0)) throw new Error('ml: empty or invalid image');
  if (!isBitmap(image)) {
    if (!image.data || image.data.length !== image.width * image.height * 4) {
      throw new Error(`ml: RgbaImage data length ${image.data?.length} does not match ${image.width}x${image.height}x4`);
    }
  }
}

function ctx2d(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | null;
  if (!ctx) throw new Error('ml: OffscreenCanvas 2D context unavailable');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

/**
 * Resamples an image to exactly tw x th as RGB RawImage. Large reductions are done in
 * halving steps so the result is properly low-pass filtered on every browser.
 */
function toRawImage(image: MlImage, tw: number, th: number): RawImage {
  let src: CanvasImageSource;
  let sw = image.width, sh = image.height;
  if (isBitmap(image)) {
    src = image;
  } else {
    const c = ctx2d(sw, sh);
    c.putImageData(new ImageData(image.data as Uint8ClampedArray<ArrayBuffer>, sw, sh), 0, 0);
    src = c.canvas;
  }
  while (sw > tw * 2 && sh > th * 2) {
    const nw = Math.max(tw, Math.ceil(sw / 2)), nh = Math.max(th, Math.ceil(sh / 2));
    const c = ctx2d(nw, nh);
    c.drawImage(src, 0, 0, sw, sh, 0, 0, nw, nh);
    src = c.canvas; sw = nw; sh = nh;
  }
  const c = ctx2d(tw, th);
  // opaque white under transparent pixels (cut-outs) rather than black
  c.fillStyle = '#fff';
  c.fillRect(0, 0, tw, th);
  c.drawImage(src, 0, 0, sw, sh, 0, 0, tw, th);
  const rgba = c.getImageData(0, 0, tw, th).data;
  const rgb = new Uint8ClampedArray(tw * th * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2];
  }
  return new RawImage(rgb, tw, th, 3);
}

function release(image: MlImage) {
  if (isBitmap(image)) image.close();
}

function disposeTensors(...ts: any[]) {
  for (const t of ts) { try { t?.dispose?.(); } catch { /* ignore */ } }
}

/* ------------------------------------------------------------------ */
/* Depth                                                               */
/* ------------------------------------------------------------------ */

async function runDepth(image: MlImage): Promise<RawDepth> {
  validateImage(image);
  const cfg = ML_MODELS.depth;
  const size = fitSize(image.width, image.height, cfg.inputSize, cfg.fit, cfg.patch);
  const raw = toRawImage(image, size.width, size.height);
  return guarded('depth', async () => {
    const { model, processor } = await loadModel('depth');
    stage('run', 'depth');
    // We already resized to a valid network resolution (aspect kept, multiple of the patch size);
    // the processor still applies the model's own rescale + normalisation.
    const { pixel_values } = await processor(raw);
    const { predicted_depth } = await model({ pixel_values });
    const dims = predicted_depth.dims as number[];
    const h = dims[dims.length - 2], w = dims[dims.length - 1];
    const data = Float32Array.from(predicted_depth.data as Float32Array);
    disposeTensors(pixel_values, predicted_depth);
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (!Number.isFinite(v)) throw new Error('depth model produced non-finite values');
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (!(max - min > 1e-6)) throw new Error('depth model produced a constant map');
    return { width: w, height: h, data, kind: 'relative-disparity' };
  });
}

/* ------------------------------------------------------------------ */
/* Segmentation (SAM)                                                  */
/* ------------------------------------------------------------------ */

interface SegState {
  key: string;
  /** Full-resolution size of the image given to segmentSetImage. */
  width: number; height: number;
  /** Size of the image inside the (padded) network input. */
  netW: number; netH: number;
  /** Padded network input size (1024). */
  pad: number;
  image_embeddings: any;
  image_positional_embeddings: any;
}
let seg: SegState | null = null;
let segCounter = 0;

function snapshotSeg(): SegSnapshot | undefined {
  if (!seg) return undefined;
  try {
    const t = (x: any) => ({ data: Float32Array.from(x.data as Float32Array), dims: [...x.dims] as number[] });
    const { key, width, height, netW, netH, pad } = seg;
    return {
      key, width, height, netW, netH, pad,
      embeddings: t(seg.image_embeddings), positional: t(seg.image_positional_embeddings),
    };
  } catch {
    return undefined; // tensors still on a dead GPU: the caller has to call segmentSetImage again
  }
}

function restoreSeg(s: SegSnapshot) {
  const { key, width, height, netW, netH, pad } = s;
  seg = {
    key, width, height, netW, netH, pad,
    image_embeddings: new Tensor('float32', s.embeddings.data, s.embeddings.dims),
    image_positional_embeddings: new Tensor('float32', s.positional.data, s.positional.dims),
  };
  segCounter = Number(key.split('-')[1]) || 0;
}

function clearSeg() {
  if (seg) disposeTensors(seg.image_embeddings, seg.image_positional_embeddings);
  seg = null;
}

async function runSegSetImage(image: MlImage): Promise<string> {
  validateImage(image);
  clearSeg();
  const width = image.width, height = image.height;
  return guarded('segment', async () => {
    const { model, processor } = await loadModel('segment');
    stage('run', 'segment');
    const ip = processor.image_processor ?? processor;
    const longest: number = ip.size?.longest_edge ?? 1024;
    const pad: number = ip.pad_size?.height ?? longest;
    const s = longest / Math.max(width, height);
    const netW = Math.max(1, Math.round(width * s)), netH = Math.max(1, Math.round(height * s));
    // Resize ourselves (never materialises the full-res photo as a JS array); the processor then
    // only normalises + pads according to the model's preprocessor config.
    const raw = toRawImage(image, netW, netH);
    const { pixel_values } = await processor(raw);
    const emb = await model.get_image_embeddings({ pixel_values });
    disposeTensors(pixel_values);
    const probe = emb.image_embeddings.data as Float32Array;
    for (let i = 0; i < probe.length; i += 997) {
      if (!Number.isFinite(probe[i])) throw new Error('SAM encoder produced non-finite embeddings');
    }
    seg = {
      key: `seg-${++segCounter}`, width, height, netW, netH, pad,
      image_embeddings: emb.image_embeddings,
      image_positional_embeddings: emb.image_positional_embeddings,
    };
    return seg.key;
  });
}

async function runSegPoints(points: SegPoint[], box?: SegBox, sizeStep = 0): Promise<SegResult> {
  if (!seg) throw new Error('segmentPoints: call segmentSetImage first');
  if (!points?.length && !box) throw new Error('segmentPoints: need at least one point or a box');
  const st = seg;
  const { model } = await loadModel('segment');
  const sx = st.netW / st.width, sy = st.netH / st.height;
  const pts: Array<{ x: number; y: number; label: number }> =
    points.map((p) => ({ x: p.x * sx, y: p.y * sy, label: p.label }));
  // The exported decoder has no `input_boxes` input (and its prompt encoder ignores SAM's corner
  // labels 2/3), so a box is emulated: if there is no positive point we prompt with the box
  // centre, we pick the candidate whose extent best matches the box, and clip the mask to the box.
  const prompt = [...pts];
  if (box && !pts.some((p) => p.label === 1)) {
    prompt.push({ x: (box.x + box.width / 2) * sx, y: (box.y + box.height / 2) * sy, label: 1 });
  }
  const n = prompt.length;
  const inputs: Record<string, any> = {
    image_embeddings: st.image_embeddings,
    image_positional_embeddings: st.image_positional_embeddings,
    input_points: new Tensor('float32', Float32Array.from(prompt.flatMap((p) => [p.x, p.y])), [1, 1, n, 2]),
    input_labels: new Tensor('int64', BigInt64Array.from(prompt.map((p) => BigInt(p.label))), [1, 1, n]),
  };
  const t0 = performance.now();
  let out: any;
  try {
    out = await model(inputs);
  } catch (e) {
    await unloadModel('segment'); // reload decoder next time; the cached embedding stays valid
    throw e;
  }
  const dims = out.pred_masks.dims as number[]; // [1, 1, C, 256, 256]
  const C = dims[dims.length - 3], lh = dims[dims.length - 2], lw = dims[dims.length - 1];
  const logits = out.pred_masks.data as Float32Array;
  const scores = Array.from(out.iou_scores.data as Float32Array).slice(0, C);
  const cell = st.pad / lw; // network pixels per logit cell (4)
  const validW = st.netW / cell, validH = st.netH / cell;
  const stats = candidateStats(
    logits, C, lw, lh, validW, validH, scores,
    prompt.map((p) => ({ x: p.x / cell, y: p.y / cell, label: p.label as 0 | 1 })),
  );
  const t1 = performance.now();
  let candidate = selectCandidate(stats, {
    singlePositiveTap: !box && points.length === 1 && points[0].label === 1,
    maxSingleTapArea: ML_MODELS.segment.maxSingleTapArea,
    singleTapScoreMargin: ML_MODELS.segment.singleTapScoreMargin,
    multiPromptScoreMargin: ML_MODELS.segment.multiPromptScoreMargin,
    box: box && [box.x * sx / cell, box.y * sy / cell, (box.x + box.width) * sx / cell, (box.y + box.height) * sy / cell],
  });
  if (!box && points.length === 1 && points[0].label === 1) {
    // Single tap on furniture: SAM scores parts (a cushion, a table top) highest. Start from the best-scoring
    // candidate and grow to a larger one while it is still a confident mask and not a jump to a whole group.
    const ok = stats.map((s, i) => ({ i, area: s.area, score: scores[i] })).filter((c) => c.area > 0 && c.area <= ML_MODELS.segment.maxSingleTapArea);
    if (ok.length) {
      let cur = ok.reduce((a, b) => (b.score > a.score ? b : a));
      for (const c of ok.filter((c) => c.area > cur.area).sort((a, b) => a.area - b.area)) {
        if (c.score >= 0.77 && c.area <= cur.area * 2.2) cur = c;
        else break;
      }
      candidate = cur.i;
    }
  }
  if (sizeStep) {
    // user asked for a bigger / smaller selection: walk SAM's candidates in area order
    const order = stats.map((s, i) => ({ i, area: s.area })).filter((c) => c.area > 0).sort((a, b) => a.area - b.area);
    const at = order.findIndex((c) => c.i === candidate);
    if (at >= 0) candidate = order[Math.min(order.length - 1, Math.max(0, at + sizeStep))].i;
  }
  const data = upsampleLogitsToAlpha(logits, lw, lh, validW, validH, st.width, st.height, candidate * lw * lh);
  if (box) clipAlphaToBox(data, st.width, st.height, box, Math.max(2, Math.max(st.width, st.height) / 256));
  disposeTensors(out.pred_masks, out.iou_scores, inputs.input_points, inputs.input_labels);
  return {
    mask: { width: st.width, height: st.height, data },
    score: scores[candidate], candidate, scores, areas: stats.map((s) => s.area),
    decodeMs: t1 - t0, upsampleMs: performance.now() - t1,
  };
}

/* ------------------------------------------------------------------ */
/* Matte (BiRefNet)                                                    */
/* ------------------------------------------------------------------ */

let matteTimer: ReturnType<typeof setTimeout> | null = null;

async function runMatte(image: MlImage): Promise<GrayImage> {
  validateImage(image);
  if (matteTimer) { clearTimeout(matteTimer); matteTimer = null; }
  const width = image.width, height = image.height;
  let raw: RawImage | null = null;
  try {
    // No WASM fallback for the matte: it cannot run there, and a matte failure (e.g. GPU out of
    // memory on a phone) must not push depth / segmentation onto the CPU.
    return await guarded('matte', async () => {
      const spec = matteSpec(await getBackend());
      const { model, processor } = await loadModel('matte');
      stage('run', 'matte');
      const size = (processor.image_processor ?? processor).size ?? { width: 1024, height: 1024 };
      raw ??= toRawImage(image, size.width, size.height);
      const { pixel_values } = await processor(raw);
      const session: any = Object.values(model.sessions)[0];
      const inputName: string = session?.inputNames?.[0] ?? 'input_image';
      const out = await model({ [inputName]: pixel_values });
      const t: any = out.output_image ?? Object.values(out)[0];
      const d = t.dims as number[];
      const oh = d[d.length - 2], ow = d[d.length - 1];
      const logits = t.data as Float32Array;
      for (let i = 0; i < logits.length; i += 1013) {
        if (!Number.isFinite(logits[i])) throw new Error('matte model produced non-finite values');
      }
      if (spec.output === 'probability') {
        // bring 0..1 probabilities into logit space so one resampler serves both kinds
        for (let i = 0; i < logits.length; i++) {
          const p = Math.min(1 - 1e-4, Math.max(1e-4, logits[i]));
          logits[i] = Math.log(p / (1 - p));
        }
      }
      const data = upsampleLogitsToAlpha(logits, ow, oh, ow, oh, width, height);
      disposeTensors(pixel_values, t);
      return { width, height, data };
    }, false);
  } finally {
    const idle = ML_MODELS.matte.idleUnloadMs;
    if (idle <= 0) await unloadModel('matte');
    else if (Number.isFinite(idle)) {
      matteTimer = setTimeout(() => { matteTimer = null; enqueue(() => unloadModel('matte')); }, idle);
    }
  }
}

/* ------------------------------------------------------------------ */
/* Job queue                                                           */
/* ------------------------------------------------------------------ */

let queue: Promise<unknown> = Promise.resolve();
function enqueue<T>(job: () => Promise<T>): Promise<T> {
  const p = queue.then(job, job);
  queue = p.catch(() => undefined);
  return p;
}

/** Runs an image job and closes the input afterwards, unless it must be handed back for a retry. */
async function withImage<T>(image: MlImage, fn: (image: MlImage) => Promise<T>): Promise<T> {
  let keep = false;
  try {
    return await fn(image);
  } catch (e) {
    keep = e instanceof WebGpuFailure;
    throw e;
  } finally {
    if (!keep) release(image);
  }
}

async function handle(req: MlRequest): Promise<{ result: unknown; transfer?: Transferable[] }> {
  switch (req.op) {
    case 'init':
      options = req.options ?? {};
      restore = req.restore ?? null;
      if (restore?.seg) restoreSeg(restore.seg);
      return { result: null };
    case 'backend':
      return { result: await getBackend() };
    case 'depth': {
      const r = await withImage(req.image, runDepth);
      return { result: r, transfer: [r.data.buffer] };
    }
    case 'segSetImage': {
      return { result: await withImage(req.image, runSegSetImage) };
    }
    case 'segPoints': {
      const r = await runSegPoints(req.points, req.box, req.sizeStep);
      return { result: r, transfer: [r.mask.data.buffer] };
    }
    case 'matte': {
      const r = await withImage(req.image, runMatte);
      return { result: r, transfer: [r.data.buffer] };
    }
    case 'preload':
      for (const k of req.which) {
        await guarded(k, () => loadModel(k), k !== 'matte');
      }
      return { result: null };
    case 'unload':
      for (const k of req.which) {
        await unloadModel(k);
        if (k === 'segment') clearSeg();
      }
      return { result: null };
    default:
      throw new Error(`ml: unknown op ${(req as any).op}`);
  }
}

self.onmessage = (ev: MessageEvent<MlRequestEnvelope>) => {
  const { id, req } = ev.data;
  enqueue(() => handle(req)).then(
    ({ result, transfer }) => post({ type: 'result', id, result }, transfer ?? []),
    (e) => {
      const message = `ml ${req.op} failed: ${errText(e)}`;
      if (!(e instanceof WebGpuFailure)) { post({ type: 'error', id, message }); return; }
      const restart: MlRestartRequest = { reason: errText(e), seg: snapshotSeg() };
      const transfer: Transferable[] = [];
      if ('image' in req) {
        restart.image = req.image;
        transfer.push(isBitmap(req.image) ? req.image : (req.image.data.buffer as ArrayBuffer));
      }
      if (restart.seg) transfer.push(restart.seg.embeddings.data.buffer, restart.seg.positional.data.buffer);
      post({ type: 'error', id, message, restart }, transfer);
    },
  );
};
