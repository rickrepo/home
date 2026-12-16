import { detectPlatform, pickRecorderMimeType, withTimeout } from './util';

/** Everything we can learn about the device up front, for a diagnostics screen and to pick code paths. */
export interface Capabilities {
  secureContext: boolean; getUserMedia: boolean; webgpu: boolean; webgpuAdapterInfo?: string; shaderF16?: boolean;
  /** immersive-ar supported. */
  webxrAr: boolean;
  /** Depth sensing can only be truly known at session start; this is "webxrAr && likely" (Android Chrome + ARCore). */
  webxrDepth: boolean;
  imageCapture: boolean; mediaRecorder: boolean; recorderMimeType?: string; webCodecs: boolean; requestVideoFrameCallback: boolean;
  deviceOrientation: boolean; orientationNeedsPermission: boolean; wakeLock: boolean; opfs: boolean; offscreenCanvas: boolean;
  deviceMemoryGb?: number; cores?: number; platform: 'ios' | 'android' | 'desktop'; standalonePwa: boolean;
}

function safe<T>(f: () => T, fallback: T): T {
  try { return f(); } catch { return fallback; }
}

/** Never throws, never prompts, resolves within ~3 s even if a probe hangs. */
export async function detectCapabilities(): Promise<Capabilities> {
  const g: any = typeof globalThis !== 'undefined' ? globalThis : {};
  const nav: any = typeof navigator !== 'undefined' ? navigator : {};
  const platform = safe(detectPlatform, 'desktop' as const);

  const caps: Capabilities = {
    secureContext: safe(() => !!g.isSecureContext, false),
    getUserMedia: safe(() => typeof nav.mediaDevices?.getUserMedia === 'function', false),
    webgpu: false,
    webxrAr: false,
    webxrDepth: false,
    imageCapture: safe(() => typeof g.ImageCapture === 'function', false),
    mediaRecorder: safe(() => typeof g.MediaRecorder === 'function', false),
    recorderMimeType: safe(pickRecorderMimeType, undefined),
    webCodecs: safe(() => typeof g.VideoDecoder === 'function' && typeof g.VideoFrame === 'function', false),
    requestVideoFrameCallback: safe(() => typeof g.HTMLVideoElement === 'function' && 'requestVideoFrameCallback' in g.HTMLVideoElement.prototype, false),
    deviceOrientation: safe(() => typeof g.DeviceOrientationEvent !== 'undefined', false),
    orientationNeedsPermission: safe(() => typeof g.DeviceOrientationEvent?.requestPermission === 'function', false),
    wakeLock: safe(() => !!nav.wakeLock && typeof nav.wakeLock.request === 'function', false),
    opfs: safe(() => typeof nav.storage?.getDirectory === 'function', false),
    offscreenCanvas: safe(() => typeof g.OffscreenCanvas === 'function', false),
    deviceMemoryGb: safe(() => (typeof nav.deviceMemory === 'number' ? nav.deviceMemory : undefined), undefined),
    cores: safe(() => (typeof nav.hardwareConcurrency === 'number' ? nav.hardwareConcurrency : undefined), undefined),
    platform,
    standalonePwa: safe(() => !!nav.standalone || !!g.matchMedia?.('(display-mode: standalone)').matches, false),
  };

  const gpu = (async () => {
    try {
      if (!nav.gpu) return;
      const adapter: any = await withTimeout(nav.gpu.requestAdapter(), 2500, 'WebGPU adapter request');
      if (!adapter) return;
      caps.webgpu = true;
      caps.shaderF16 = safe(() => !!adapter.features?.has('shader-f16'), false);
      const info: any = adapter.info ?? (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : undefined);
      if (info) {
        const s = [info.vendor, info.architecture, info.device, info.description].filter((x: unknown) => typeof x === 'string' && x).join(' / ');
        if (s) caps.webgpuAdapterInfo = s;
      }
    } catch { /* no webgpu */ }
  })();

  const xr = (async () => {
    try {
      if (!nav.xr || typeof nav.xr.isSessionSupported !== 'function') return;
      caps.webxrAr = !!(await withTimeout(nav.xr.isSessionSupported('immersive-ar'), 2500, 'WebXR probe'));
      // The depth-sensing module ships in Chrome for Android (ARCore). Not on iOS Safari.
      caps.webxrDepth = caps.webxrAr && platform === 'android' && typeof g.XRDepthInformation !== 'undefined';
    } catch { /* no xr */ }
  })();

  await Promise.all([gpu, xr]);
  return caps;
}
