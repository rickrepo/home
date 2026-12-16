/** Small shared helpers for the capture module (no DOM access at import time). */

export function withTimeout<T>(p: Promise<T>, ms: number, what = 'operation'): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error(`${what} timed out`)), ms);
    p.then(
      (v) => { clearTimeout(t); resolve(v); },
      (e) => { clearTimeout(t); reject(e); },
    );
  });
}

export function fitSize(w: number, h: number, maxSize?: number): { width: number; height: number } {
  if (!maxSize || maxSize <= 0 || Math.max(w, h) <= maxSize) return { width: w, height: h };
  const s = maxSize / Math.max(w, h);
  return { width: Math.max(1, Math.round(w * s)), height: Math.max(1, Math.round(h * s)) };
}

export type AnyCanvas = HTMLCanvasElement | OffscreenCanvas;

export function makeCanvas(w: number, h: number): AnyCanvas {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

export function drawToCanvas(source: CanvasImageSource, sw: number, sh: number, maxSize?: number): AnyCanvas {
  const { width, height } = fitSize(sw, sh, maxSize);
  const c = makeCanvas(width, height);
  const ctx = c.getContext('2d') as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  if (!ctx) throw new Error('Could not create a 2D canvas (out of memory?)');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, width, height);
  return c;
}

export function canvasToBlob(c: AnyCanvas, type = 'image/jpeg', quality = 0.95): Promise<Blob> {
  if ('convertToBlob' in c) return c.convertToBlob({ type, quality });
  return new Promise<Blob>((resolve, reject) =>
    c.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode image'))), type, quality));
}

/**
 * Current frame of a <video> as an ImageBitmap, optionally downscaled so the long side is ≤ maxSize.
 * Tries the direct (GPU, zero-copy where possible) createImageBitmap(video) path first and falls
 * back to a canvas draw (older Safari rejects createImageBitmap(video, options)).
 */
export async function videoToBitmap(video: HTMLVideoElement, maxSize?: number, forceCanvas = false): Promise<ImageBitmap> {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) throw new Error('Video has no frame yet');
  const { width, height } = fitSize(vw, vh, maxSize);
  if (!forceCanvas) {
    try {
      const bmp = width === vw && height === vh
        ? await createImageBitmap(video)
        : await createImageBitmap(video, { resizeWidth: width, resizeHeight: height, resizeQuality: 'medium' });
      // Some engines ignore resize options silently — verify.
      if (bmp.width === width && bmp.height === height) return bmp;
      bmp.close();
    } catch { /* fall through to canvas */ }
  }
  const c = drawToCanvas(video, vw, vh, maxSize);
  if ('transferToImageBitmap' in c) return c.transferToImageBitmap();
  return createImageBitmap(c);
}

export function detectPlatform(): 'ios' | 'android' | 'desktop' {
  if (typeof navigator === 'undefined') return 'desktop';
  const ua = navigator.userAgent || '';
  if (/android/i.test(ua)) return 'android';
  if (/iPhone|iPad|iPod/i.test(ua)) return 'ios';
  // iPadOS pretends to be a Mac.
  if (/Macintosh/i.test(ua) && (navigator.maxTouchPoints ?? 0) > 1) return 'ios';
  return 'desktop';
}

const RECORDER_MP4 = [
  'video/mp4;codecs=avc1.640028', 'video/mp4;codecs=avc1.42E01E', 'video/mp4;codecs=avc1', 'video/mp4;codecs=h264', 'video/mp4',
];
const RECORDER_WEBM = [
  'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm;codecs=h264', 'video/webm',
];

/** Best MediaRecorder container/codec: mp4/h264 on Safari (all iOS browsers are WebKit), webm/vp9 elsewhere. */
export function pickRecorderMimeType(): string | undefined {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') return undefined;
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const safari = detectPlatform() === 'ios' || (/Safari/i.test(ua) && !/Chrome|Chromium|Edg|OPR|Android/i.test(ua));
  const order = safari ? [...RECORDER_MP4, ...RECORDER_WEBM] : [...RECORDER_WEBM, ...RECORDER_MP4];
  for (const m of order) {
    try { if (MediaRecorder.isTypeSupported(m)) return m; } catch { /* ignore */ }
  }
  return undefined;
}
