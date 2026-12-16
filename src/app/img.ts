import type { RgbaImage, GrayImage, Vec3 } from '../core/types';

export function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w));
  c.height = Math.max(1, Math.round(h));
  return c;
}

/** Decodes a blob honouring EXIF orientation. */
export async function decode(blob: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return await createImageBitmap(img);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

export function fitSize(w: number, h: number, maxSide: number) {
  const s = Math.min(1, maxSide / Math.max(w, h));
  return { width: Math.max(1, Math.round(w * s)), height: Math.max(1, Math.round(h * s)), scale: s };
}

export function drawToCanvas(src: CanvasImageSource, w: number, h: number): HTMLCanvasElement {
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

export function toRgba(src: CanvasImageSource, w: number, h: number): RgbaImage {
  const c = drawToCanvas(src, w, h);
  const d = c.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, c.width, c.height);
  return { width: d.width, height: d.height, data: d.data };
}

export function rgbaToCanvas(img: RgbaImage): HTMLCanvasElement {
  const c = makeCanvas(img.width, img.height);
  const data = new Uint8ClampedArray(img.data.buffer.slice(img.data.byteOffset, img.data.byteOffset + img.data.byteLength) as ArrayBuffer);
  c.getContext('2d')!.putImageData(new ImageData(data, img.width, img.height), 0, 0);
  return c;
}

export function canvasToBlob(c: HTMLCanvasElement, type = 'image/png', quality?: number): Promise<Blob> {
  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error('Could not encode image'))), type, quality));
}

export const rgbaToBlob = (img: RgbaImage, type = 'image/png', q?: number) => canvasToBlob(rgbaToCanvas(img), type, q);

/** Tinted overlay canvas for showing a selection mask. */
export function maskToOverlay(mask: GrayImage, color: [number, number, number] = [56, 189, 248]): HTMLCanvasElement {
  const c = makeCanvas(mask.width, mask.height);
  const ctx = c.getContext('2d')!;
  const id = ctx.createImageData(mask.width, mask.height);
  const d = id.data;
  const m = mask.data;
  const w = mask.width, h = mask.height;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const on = m[i] >= 128;
      // 2px bright outline where the mask flips
      const edge = on && (x < 2 || y < 2 || x >= w - 2 || y >= h - 2 || m[i - 2] < 128 || m[i + 2] < 128 || m[i - 2 * w] < 128 || m[i + 2 * w] < 128);
      const o = i * 4;
      d[o] = edge ? 255 : color[0];
      d[o + 1] = edge ? 255 : color[1];
      d[o + 2] = edge ? 255 : color[2];
      d[o + 3] = edge ? 255 : on ? 110 : 0;
    }
  }
  ctx.putImageData(id, 0, 0);
  return c;
}

const lin = (v: number) => Math.pow(v / 255, 2.2);
/** Mean linear RGB of an image — a cheap illumination proxy. */
export function meanLight(src: CanvasImageSource): Vec3 {
  const img = toRgba(src, 48, 48);
  let r = 0, g = 0, b = 0;
  const n = img.width * img.height;
  for (let i = 0; i < n; i++) {
    r += lin(img.data[i * 4]);
    g += lin(img.data[i * 4 + 1]);
    b += lin(img.data[i * 4 + 2]);
  }
  return [r / n, g / n, b / n];
}
