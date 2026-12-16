/**
 * Main-thread client for the Restage ML worker.
 *
 *   const ml = new MlClient({ onProgress: (p) => ... });
 *   const depth = await ml.estimateDepth(bitmap);
 *   await ml.segmentSetImage(bitmap2);
 *   const { mask } = await ml.segmentPoints([{ x, y, label: 1 }]);
 *
 * OWNERSHIP OF INPUT IMAGES
 * - `ImageBitmap` inputs are TRANSFERRED to the worker: after the call the caller's bitmap is
 *   detached (width/height 0, unusable). If you still need it, pass a copy:
 *   `ml.estimateDepth(await createImageBitmap(bitmap))`, or pass `{ transfer: false }`
 *   (structured-clones the bitmap, which costs a copy).
 * - `RgbaImage` inputs are COPIED by default (the caller keeps its pixels). Pass
 *   `{ transfer: true }` to hand the buffer over without a copy (the caller's `data` is detached).
 * - Results (depth data, masks) are transferred from the worker; the caller owns them.
 *
 * All calls are queued and run strictly one at a time. The worker is created lazily on first use.
 *
 * BACKEND FALLBACK
 * If a WebGPU session fails to create or run (incl. a lost GPU device), the worker is replaced
 * ONCE by a WASM-only worker, the failed call is retried there transparently, and `backend()`
 * reports `{ device: 'wasm', note: 'WebGPU failed, fell back to WASM (CPU): ...' }` from then on.
 * The cached SAM embedding survives the restart. `matte()` is excluded (it needs WebGPU).
 */
import type { GrayImage, RawDepth, RgbaImage } from '../core/types';
import type {
  MlBackendInfo, MlImage, MlProgress, MlRequest, MlRequestEnvelope, MlResponse, MlRestartRequest,
  MlRestore, MlResultMap, MlWorkerOptions, SegBox, SegPoint, SegResult,
} from './protocol';
import type { MlModelKey } from './models';

export type { MlBackendInfo, MlImage, MlProgress, MlWorkerOptions, SegBox, SegPoint, SegResult };
export type { MlModelKey };

export interface MlClientOptions {
  onProgress?: (p: MlProgress) => void;
  /** Debug / test overrides (force a backend, override dtypes). */
  worker?: MlWorkerOptions;
}
export interface MlImageOptions {
  /** See "ownership of input images" above. Default: true for ImageBitmap, false for RgbaImage. */
  transfer?: boolean;
}

interface Pending { resolve: (v: any) => void; reject: (e: Error) => void }
class RestartSignal extends Error {
  constructor(message: string, readonly restart: MlRestartRequest) { super(message); }
}

export class MlClient {
  private worker: Worker | null = null;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private disposed = false;
  /** Calls are posted to the worker one at a time, so a worker restart only ever affects one job. */
  private chain: Promise<unknown> = Promise.resolve();
  /** Set once WebGPU failed and the worker was replaced by a WASM-only one. */
  private restore: MlRestore | null = null;
  private readonly opts: MlClientOptions;

  constructor(opts: MlClientOptions = {}) {
    this.opts = opts;
  }

  /** Which backend the worker uses (probes WebGPU; does not download any model). Reflects a WASM fallback in `note` once it happened. */
  backend(): Promise<MlBackendInfo> {
    return this.call({ op: 'backend' });
  }

  /** Monocular depth. Output keeps the image aspect ratio (network resolution, long side ~518), kind 'relative-disparity' for Depth Anything V2. */
  estimateDepth(image: MlImage, o?: MlImageOptions): Promise<RawDepth> {
    return this.call({ op: 'depth', image }, this.imageTransfer(image, o));
  }

  /** Computes + caches the SAM image embedding. Returns a key. Only one image is "current". */
  segmentSetImage(image: MlImage, o?: MlImageOptions): Promise<string> {
    return this.call({ op: 'segSetImage', image }, this.imageTransfer(image, o));
  }

  /**
   * Decodes a mask for the current image from point prompts (+ optional box), in pixel coords of
   * the image given to segmentSetImage. mask is FULL image resolution, 0..255 soft
   * (sigmoid of bilinearly upsampled logits * 255, not thresholded).
   * Pass ALL points of the current selection each time (the decoder is stateless).
   */
  segmentPoints(points: SegPoint[], box?: SegBox, sizeStep = 0): Promise<SegResult> {
    // sizeStep: 0 = automatic choice; +1 / -1 = the next larger / smaller of SAM's three candidate masks.
    return this.call({ op: 'segPoints', points, box, sizeStep });
  }

  /** Optional high-quality matte (BiRefNet-lite) of the salient object in an image crop; alpha at input resolution. Loaded lazily only when called. */
  matte(image: MlImage, o?: MlImageOptions): Promise<GrayImage> {
    return this.call({ op: 'matte', image }, this.imageTransfer(image, o));
  }

  /** Preload (download + create sessions for) models: which = subset of ['depth','segment','matte']. */
  async preload(which: MlModelKey[]): Promise<void> {
    await this.call({ op: 'preload', which });
  }

  /** Free model sessions (and the cached SAM embedding for 'segment') to reclaim memory. They reload from the browser cache on next use. */
  async unload(which: MlModelKey[]): Promise<void> {
    await this.call({ op: 'unload', which });
  }

  /** Terminates the worker. Pending calls reject. The client cannot be used afterwards. */
  dispose(): void {
    this.disposed = true;
    this.worker?.terminate();
    this.worker = null;
    this.failAll(new Error('MlClient disposed'));
  }

  /* -------------------------------------------------------------- */

  private imageTransfer(image: MlImage, o?: MlImageOptions): Transferable[] {
    const isBitmap = typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap;
    const transfer = o?.transfer ?? isBitmap;
    if (!transfer) return [];
    return isBitmap ? [image as ImageBitmap] : [(image as RgbaImage).data.buffer as ArrayBuffer];
  }

  private failAll(err: Error) {
    const all = [...this.pending.values()];
    this.pending.clear();
    for (const p of all) p.reject(err);
  }

  private ensureWorker(): Worker {
    if (this.disposed) throw new Error('MlClient disposed');
    if (this.worker) return this.worker;
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (ev: MessageEvent<MlResponse>) => {
      const m = ev.data;
      if (m.type === 'progress') {
        try { this.opts.onProgress?.(m.progress); } catch (e) { console.error(e); }
        return;
      }
      const p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      if (m.type === 'result') p.resolve(m.result);
      else p.reject(m.restart ? new RestartSignal(m.message, m.restart) : new Error(m.message));
    };
    w.onerror = (ev) => {
      // Script failed to load or an uncaught error escaped the job queue: the worker is unusable.
      ev.preventDefault?.();
      if (this.worker === w) this.worker = null;
      w.terminate();
      this.failAll(new Error(`ML worker crashed: ${ev.message || 'failed to load'}`));
    };
    w.onmessageerror = () => this.failAll(new Error('ML worker message could not be deserialised'));
    this.worker = w;
    const init: MlRequestEnvelope = {
      id: 0, req: { op: 'init', options: this.opts.worker ?? {}, restore: this.restore ?? undefined },
    };
    const seg = this.restore?.seg;
    w.postMessage(init, seg ? [seg.embeddings.data.buffer, seg.positional.data.buffer] : []);
    if (this.restore) this.restore = { reason: this.restore.reason }; // the embedding now lives in the worker
    return w;
  }

  /**
   * Queues a request. If the worker reports that WebGPU failed, it is replaced by a WASM-only
   * worker (once) and the request is retried there with the image the old worker handed back.
   */
  private call<K extends MlRequest['op']>(
    req: Extract<MlRequest, { op: K }>, transfer: Transferable[] = [],
  ): Promise<MlResultMap[K]> {
    const run = async (): Promise<MlResultMap[K]> => {
      try {
        return await this.post<MlResultMap[K]>(req, transfer);
      } catch (e) {
        if (!(e instanceof RestartSignal) || this.restore || this.disposed) {
          throw e instanceof RestartSignal ? new Error(e.message) : e;
        }
        const { reason, image, seg } = e.restart;
        console.warn(`[ml] WebGPU failed (${reason}); restarting the ML worker on WASM`);
        this.restore = { reason, seg };
        this.worker?.terminate();
        this.worker = null;
        const retry = image ? { ...req, image } : req;
        const t: Transferable[] = !image ? []
          : typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap ? [image]
          : [(image as RgbaImage).data.buffer as ArrayBuffer];
        return await this.post<MlResultMap[K]>(retry as MlRequest, t);
      }
    };
    const p = this.chain.then(run, run);
    this.chain = p.catch(() => undefined);
    return p;
  }

  private post<T>(req: MlRequest, transfer: Transferable[]): Promise<T> {
    return new Promise((resolve, reject) => {
      let w: Worker;
      try { w = this.ensureWorker(); } catch (e) { reject(e as Error); return; }
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      try {
        w.postMessage({ id, req } satisfies MlRequestEnvelope, transfer);
      } catch (e) {
        this.pending.delete(id);
        reject(e instanceof Error ? e : new Error(String(e)));
      }
    });
  }
}
