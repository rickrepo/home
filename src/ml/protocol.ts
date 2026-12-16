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
  /** Whether `matte()` can run on this device (extension to the agreed surface; lets the UI hide the HQ-matte option). */
  matteAvailable?: boolean;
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
  /**
   * Test hook to exercise the automatic WASM fallback on a WebGPU machine:
   * 'throw' makes the first WebGPU job throw; 'destroy-device' destroys ONNX Runtime's GPUDevice
   * right before the first WebGPU job (a real "device lost").
   */
  debugFailWebGpu?: 'throw' | 'destroy-device';
  /** Restrict the hook above to jobs of this model. */
  debugFailOn?: 'depth' | 'segment' | 'matte';
  /** Force the ORT wasm runtime flavour (default: asyncify when the browser has a WebGPU adapter, else plain). */
  forceRuntime?: 'asyncify' | 'plain';
  /** WASM thread count (only effective when the page is cross-origin isolated). */
  wasmThreads?: number;
}

/** The cached SAM embedding, in a form that survives a worker restart. */
export interface SegSnapshot {
  key: string;
  width: number; height: number; netW: number; netH: number; pad: number;
  embeddings: { data: Float32Array; dims: number[] };
  positional: { data: Float32Array; dims: number[] };
}
/** Sent by the client to a worker that replaces one whose WebGPU backend failed. */
export interface MlRestore {
  /** Why WebGPU was abandoned (ends up in MlBackendInfo.note). */
  reason: string;
  seg?: SegSnapshot;
}
/** Attached to an error response when the worker must be replaced by a WASM-only one. */
export interface MlRestartRequest {
  reason: string;
  /** The job's input image, handed back so the client can retry the job. */
  image?: MlImage;
  seg?: SegSnapshot;
}

export type MlRequest =
  | { op: 'init'; options: MlWorkerOptions; restore?: MlRestore }
  | { op: 'backend' }
  | { op: 'depth'; image: MlImage }
  | { op: 'segSetImage'; image: MlImage }
  | { op: 'segPoints'; points: SegPoint[]; box?: SegBox; sizeStep?: number }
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
  | { type: 'error'; id: number; message: string; restart?: MlRestartRequest }
  | { type: 'progress'; progress: MlProgress };
