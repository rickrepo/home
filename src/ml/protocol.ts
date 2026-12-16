/** Message protocol between src/ml/client.ts (main thread) and src/ml/worker.ts. */
import type { GrayImage, RawDepth, RgbaImage } from '../core/types';
import type { MlModelKey } from './models';

export interface MlProgress {
  stage: 'download' | 'init' | 'run';
  /** 'depth' | 'segment' | 'matte' */
  model: string;
  /** Bytes (download stage only; summed over the model's weight files). */
  loaded?: number;
  total?: number;
}
export interface MlBackendInfo {
  device: 'webgpu' | 'wasm';
  fp16: boolean;
  note?: string;
}
export type MlImage = ImageBitmap | RgbaImage;
export interface SegPoint { x: number; y: number; label: 0 | 1 }
export interface SegBox { x: number; y: number; width: number; height: number }

export interface SegResult {
  mask: GrayImage;
  score: number;
  /** Index (0..2) of the SAM candidate that was chosen and the IoU scores / area fractions of all candidates (diagnostics). */
  candidate: number;
  scores: number[];
  areas: number[];
  /** Worker-side timings: decoder session run, and full-res upsample. */
  decodeMs: number;
  upsampleMs: number;
}

/** Debug / test overrides. Not needed in production. */
export interface MlWorkerOptions {
  /** Force a backend instead of auto-detecting. */
  forceDevice?: 'webgpu' | 'wasm';
  /** Override dtypes, e.g. { depth: 'fp32', segmentEncoder: 'fp32', segmentDecoder: 'q8', matte: 'fp16' }. */
  dtype?: Partial<Record<'depth' | 'segmentEncoder' | 'segmentDecoder' | 'matte', 'fp32' | 'fp16' | 'q8'>>;
  /** Use this matte model when running on WASM (see ML_MODELS.matte.wasmFallback). */
  matteWasmFallback?: { id: string; dtype: 'fp32' | 'fp16' | 'q8'; output: 'logits' | 'probability' };
  /** Test hook: make the first WebGPU job throw, to exercise the automatic WASM fallback. */
  debugFailWebGpuOnce?: boolean;
  /** WASM thread count (only effective when the page is cross-origin isolated). */
  wasmThreads?: number;
}

export type MlRequest =
  | { op: 'init'; options: MlWorkerOptions }
  | { op: 'backend' }
  | { op: 'depth'; image: MlImage }
  | { op: 'segSetImage'; image: MlImage }
  | { op: 'segPoints'; points: SegPoint[]; box?: SegBox }
  | { op: 'matte'; image: MlImage }
  | { op: 'preload'; which: MlModelKey[] }
  | { op: 'unload'; which: MlModelKey[] };

export interface MlResultMap {
  init: null;
  backend: MlBackendInfo;
  depth: RawDepth;
  segSetImage: string;
  segPoints: SegResult;
  matte: GrayImage;
  preload: null;
  unload: null;
}

export type MlRequestEnvelope = { id: number; req: MlRequest };
export type MlResponse =
  | { type: 'result'; id: number; result: unknown }
  | { type: 'error'; id: number; message: string }
  | { type: 'progress'; progress: MlProgress };
