/**
 * Single place to configure which models / weights the ML worker uses.
 *
 * dtype names are transformers.js dtypes and map to ONNX file suffixes:
 *   'fp32' -> model.onnx, 'fp16' -> model_fp16.onnx, 'q8' -> model_quantized.onnx
 *
 * Each model lists the dtype to use per backend flavour:
 *   webgpuF16 : WebGPU adapter with the `shader-f16` feature
 *   webgpu    : WebGPU adapter without `shader-f16`
 *   wasm      : CPU fallback (single- or multi-threaded WASM)
 */
export type MlDtype = 'fp32' | 'fp16' | 'q8';
export type MlModelKey = 'depth' | 'segment' | 'matte';

export interface DtypeByBackend { webgpuF16: MlDtype; webgpu: MlDtype; wasm: MlDtype }

export interface MlModelsConfig {
  depth: {
    id: string;
    dtype: DtypeByBackend;
    /**
     * Network input size in pixels (rounded to a multiple of `patch`).
     * fit 'long'  : the LONG image side becomes `inputSize` (fast; ~518x350 for a 3:2 photo).
     * fit 'short' : the SHORT image side becomes `inputSize` (the reference Depth Anything
     *               behaviour; ~2.2x the pixels / time for a 3:2 photo, slightly sharper).
     */
    inputSize: number;
    fit: 'long' | 'short';
    patch: number;
  };
  segment: {
    id: string;
    /** Image encoder: runs once per image on the selected backend. */
    encoderDtype: DtypeByBackend;
    /**
     * Prompt encoder + mask decoder: ALWAYS runs on WASM (a few ms per tap; avoids GPU
     * read-backs and known WebGPU operator issues in the SAM decoder).
     */
    decoderDtype: MlDtype;
    /** For a single positive tap: candidates covering more than this fraction of the image are treated as "background/whole scene" and avoided. */
    maxSingleTapArea: number;
  };
  matte: {
    id: string;
    dtype: DtypeByBackend;
    /** Extra ONNX Runtime session options when running on WASM (memory tuning). */
    wasmSessionOptions: Record<string, unknown>;
    /** Dispose the (large) matte session after this many ms without use. 0 = right after each call, Infinity = never. */
    idleUnloadMs: number;
  };
}

export const ML_MODELS: MlModelsConfig = {
  depth: {
    id: 'onnx-community/depth-anything-v2-small',
    // fp16 50 MB | fp32 99 MB | q8 27 MB
    dtype: { webgpuF16: 'fp16', webgpu: 'fp32', wasm: 'q8' },
    inputSize: 518,
    fit: 'long',
    patch: 14,
  },
  segment: {
    id: 'Xenova/slimsam-77-uniform',
    // encoder: fp16 12 MB | fp32 23 MB | q8 9 MB
    encoderDtype: { webgpuF16: 'fp16', webgpu: 'fp32', wasm: 'q8' },
    // decoder: fp32 16.5 MB | q8 4.9 MB
    decoderDtype: 'fp32',
    maxSingleTapArea: 0.6,
  },
  matte: {
    id: 'onnx-community/BiRefNet_lite-ONNX',
    // fp16 114 MB | fp32 224 MB (no quantized export exists)
    dtype: { webgpuF16: 'fp16', webgpu: 'fp32', wasm: 'fp32' },
    wasmSessionOptions: { enableCpuMemArena: false, enableMemPattern: false },
    idleUnloadMs: 30_000,
  },
};
