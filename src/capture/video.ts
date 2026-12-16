import { videoToBitmap } from './util';

export interface ExtractedFrame { bitmap: ImageBitmap; time: number; index: number; total: number }
export interface ExtractOptions {
  /** Sampling rate, default 3. */
  fps?: number;
  /** Default 60. If duration·fps exceeds it, frames are spread evenly over the whole clip instead. */
  maxFrames?: number;
  /** Long side of the delivered bitmaps (downscaled for analysis). Default: full resolution. */
  maxSize?: number;
  /** Called sequentially; the next seek starts only after the returned promise settles. The receiver owns (and should close()) the bitmap. */
  onFrame: (f: ExtractedFrame) => void | Promise<void>;
  signal?: AbortSignal;
}

function abortError(): Error {
  const e = new Error('Video frame extraction was cancelled.');
  e.name = 'AbortError';
  return e;
}

function once(target: EventTarget, events: string[], timeoutMs: number): Promise<string> {
  return new Promise<string>((resolve) => {
    const done = (name: string) => {
      clearTimeout(t);
      events.forEach((e) => target.removeEventListener(e, handlers[e]));
      resolve(name);
    };
    const handlers: Record<string, () => void> = {};
    for (const e of events) { handlers[e] = () => done(e); target.addEventListener(e, handlers[e]); }
    const t = setTimeout(() => done('timeout'), timeoutMs);
  });
}

interface Opened { video: HTMLVideoElement; duration: number; width: number; height: number; close(): void }

/** Hidden, DOM-attached (iOS decodes more reliably that way), muted, inline <video> for a blob, ready to seek. */
async function openVideo(blob: Blob): Promise<Opened> {
  const url = URL.createObjectURL(blob);
  const video = document.createElement('video');
  video.muted = true; video.playsInline = true; video.preload = 'auto'; video.crossOrigin = 'anonymous';
  video.setAttribute('muted', ''); video.setAttribute('playsinline', ''); video.setAttribute('webkit-playsinline', '');
  video.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none;z-index:-1';
  (document.body ?? document.documentElement).appendChild(video);
  const close = () => {
    try { video.pause(); video.removeAttribute('src'); video.load(); } catch { /* ignore */ }
    video.remove();
    URL.revokeObjectURL(url);
  };
  try {
    video.src = url;
    video.load();
    if (video.readyState < 1) {
      const ev = await once(video, ['loadedmetadata', 'error'], 20000);
      if (ev !== 'loadedmetadata' && video.readyState < 1) throw new Error('This video could not be opened (unsupported format?).');
    }
    // iOS only decodes pixels after a play() — muted inline playback needs no gesture.
    if (video.readyState < 2) {
      try { await video.play(); } catch { /* ignore */ }
      if (video.readyState < 2) await once(video, ['loadeddata', 'canplay', 'error'], 8000);
    }
    try { video.pause(); } catch { /* ignore */ }

    // MediaRecorder webm (Chrome) has no duration in its header → Infinity/NaN. Seeking far past the end
    // makes the browser scan the file and report the real duration.
    if (!isFinite(video.duration) || video.duration <= 0) {
      video.currentTime = 1e9;
      const t0 = performance.now();
      while ((!isFinite(video.duration) || video.duration <= 0) && performance.now() - t0 < 15000) {
        await once(video, ['durationchange', 'seeked', 'error'], 500);
        if (video.error) break;
      }
      if (video.seeking) await once(video, ['seeked'], 5000);
      let d = video.duration;
      if (!isFinite(d) || d <= 0) d = video.currentTime;           // clamped to the end by the big seek
      if (!isFinite(d) || d <= 0) {
        const b = video.seekable;
        d = b.length ? b.end(b.length - 1) : 0;
      }
      if (!isFinite(d) || d <= 0) throw new Error('Could not determine the length of this video.');
      return { video, duration: d, width: video.videoWidth, height: video.videoHeight, close };
    }
    if (!video.videoWidth || !video.videoHeight) throw new Error('This file has no video track that can be decoded.');
    return { video, duration: video.duration, width: video.videoWidth, height: video.videoHeight, close };
  } catch (e) {
    close();
    throw e;
  }
}

/** Seek and wait until the frame for `time` is really presented (seeked + requestVideoFrameCallback where available). */
async function seekTo(video: HTMLVideoElement, time: number): Promise<void> {
  const hasRvfc = typeof (video as any).requestVideoFrameCallback === 'function';
  let presented = false;
  let wake: (() => void) | null = null;
  let handle = 0;
  if (hasRvfc) {
    // Register BEFORE seeking so the frame cannot slip past us.
    handle = (video as any).requestVideoFrameCallback(() => { presented = true; wake?.(); });
  }
  if (Math.abs(video.currentTime - time) < 1e-4 && !video.seeking && video.readyState >= 2) {
    // Already there: no 'seeked' will fire.
  } else {
    const p = once(video, ['seeked', 'error'], 10000);
    video.currentTime = time;
    const ev = await p;
    if (ev === 'error' || video.error) throw new Error('Could not decode this part of the video.');
  }
  if (hasRvfc && !presented) {
    // After 'seeked' the new frame is normally composited within a frame or two; do not hang if the callback never comes
    // (paused videos off-screen are not guaranteed to fire it).
    await new Promise<void>((resolve) => { wake = resolve; setTimeout(resolve, 120); });
    if (!presented) { try { (video as any).cancelVideoFrameCallback(handle); } catch { /* ignore */ } }
  } else if (!hasRvfc) {
    if (video.readyState < 2) await once(video, ['loadeddata', 'canplay'], 1000);
    await new Promise<void>((r) => setTimeout(r, 30));
  }
}

/**
 * Decodes a recorded/imported video and yields frames spread over its duration (hidden <video> + seeking:
 * works everywhere incl. iOS). Rotation metadata is applied by the video element, so frames arrive upright.
 */
export async function extractVideoFrames(
  video: Blob,
  opts: ExtractOptions,
): Promise<{ duration: number; width: number; height: number; frames: number }> {
  const { signal } = opts;
  if (signal?.aborted) throw abortError();
  const fps = opts.fps && opts.fps > 0 ? opts.fps : 3;
  const maxFrames = Math.max(1, Math.floor(opts.maxFrames ?? 60));
  const o = await openVideo(video);
  try {
    const total = Math.max(1, Math.min(maxFrames, Math.round(o.duration * fps)));
    // Sample at the centre of `total` equal slices: evenly spread, never exactly 0 or the (often undecodable) very end.
    let frames = 0;
    let lastTime = -1;
    for (let i = 0; i < total; i++) {
      if (signal?.aborted) throw abortError();
      const t = Math.min(Math.max(0, o.duration - 0.01), ((i + 0.5) * o.duration) / total);
      try {
        await seekTo(o.video, t);
      } catch (e) {
        if (frames === 0 && i === total - 1) throw e;
        continue;                                    // skip a corrupt stretch, keep going
      }
      if (signal?.aborted) throw abortError();
      const time = o.video.currentTime;
      if (time <= lastTime) continue;                // seek snapped back to an already delivered frame
      lastTime = time;
      const bitmap = await videoToBitmap(o.video, opts.maxSize);
      await opts.onFrame({ bitmap, time, index: frames, total });
      frames++;
    }
    return { duration: o.duration, width: o.video.videoWidth || o.width, height: o.video.videoHeight || o.height, frames };
  } finally {
    o.close();
  }
}

/** Re-extract one frame (full resolution unless maxSize is given), e.g. the frame the user picked from the analysis pass. */
export async function grabVideoFrameAt(video: Blob, time: number, maxSize?: number): Promise<ImageBitmap> {
  const o = await openVideo(video);
  try {
    const t = Math.min(Math.max(0, time), Math.max(0, o.duration - 0.01));
    await seekTo(o.video, t);
    return await videoToBitmap(o.video, maxSize);
  } finally {
    o.close();
  }
}
