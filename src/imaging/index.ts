/**
 * Classical image processing for Restage. Pure TypeScript on typed arrays:
 * no DOM, no canvas, no dependencies — safe in Web Workers and node.
 */
export { resizeRgba, resizeGray, resizeFloat, cropRgba, cropGray, cropFloat } from './resample';
export { dilate, erode, blurGray, largestComponent, fillHoles, maskBounds, maskArea, labelComponents } from './mask';
export { refineAlpha, decontaminate, liftObject } from './matting';
export type { RefineAlphaOptions } from './matting';
export { inpaint, fillFloat } from './inpaint';
export type { InpaintOptions } from './inpaint';
export { sharpness, exposureClipping, frameSignature, signatureDistance, selectKeyframes } from './quality';
export { colorStats, matchColor } from './color';
export type { ColorStats } from './color';
export { boxBlur, edtSq, pushPull, makeRng } from './util';
