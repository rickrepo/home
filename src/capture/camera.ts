import type { Intrinsics } from '../core/types';
import { canvasToBlob, detectPlatform, drawToCanvas, pickRecorderMimeType, videoToBitmap, withTimeout } from './util';

export interface LensInfo { deviceId: string; label: string; kind: 'wide' | 'ultrawide' | 'tele' | 'unknown'; focal35: number }
export interface CameraState {
  width: number; height: number; frameRate?: number; lens?: LensInfo;
  zoom?: { min: number; max: number; step: number; value: number }; torch?: boolean; torchAvailable: boolean;
  focusModes?: string[]; exposureCompensation?: { min: number; max: number; step: number; value: number };
}
export interface CameraStartOptions { deviceId?: string; preferResolution?: 'max' | '1080p' | '720p'; audio?: boolean }
export interface StillCapture { bitmap: ImageBitmap; blob: Blob; width: number; height: number; intrinsics: Intrinsics; source: 'takePhoto' | 'videoFrame' }

/** 35 mm-equivalent focal length guesses per lens class (phones 2020-2026: main 24-26 mm, ultra-wide 13-14 mm, tele 50-120 mm). */
export const FOCAL35 = { wide: 26, ultrawide: 13.5, tele: 77, unknown: 26 } as const;
const DIAG35 = 43.27;

/**
 * Pinhole intrinsics from a 35 mm-equivalent focal length.
 * The 35 mm equivalence is defined on the diagonal of the FULL 4:3 sensor frame. A 16:9 (or any other
 * aspect) stream is a crop of that frame which keeps the long side, so we reconstruct the 4:3 frame
 * that contains the image:  long = max(L, S·4/3),  diag = long·5/4,  f_px = focal35/43.27 · diag.
 * (4032×3024 → diag 5040; 1920×1080 → 4:3 frame 1920×1440 → diag 2400, not 2203.)
 * Square pixels, principal point at the centre. Digital zoom multiplies f.
 */
export function intrinsicsFromFocal35(focal35: number, width: number, height: number, zoomFactor = 1): Intrinsics {
  const L = Math.max(width, height), S = Math.min(width, height);
  const sensorLong = Math.max(L, (S * 4) / 3);
  const f = (focal35 * zoomFactor / DIAG35) * sensorLong * 1.25;
  return { width, height, fx: f, fy: f, cx: width / 2, cy: height / 2 };
}

/** Field of view (radians) of intrinsics. */
export function fovFromIntrinsics(k: Intrinsics): { hfov: number; vfov: number } {
  return { hfov: 2 * Math.atan(k.width / (2 * k.fx)), vfov: 2 * Math.atan(k.height / (2 * k.fy)) };
}

/** Classify a camera from its MediaDeviceInfo label. `rear` false = front/unknown-facing camera. */
export function classifyLens(label: string): { rear: boolean; front: boolean; kind: LensInfo['kind']; focal35: number; virtual: boolean; index?: number } {
  const l = label.toLowerCase();
  const front = /front|user|selfie|facetime|true ?depth|facing front/.test(l);
  const rear = !front && /back|rear|environment|facing back/.test(l);
  // Android Chrome: "camera2 0, facing back" (index = Camera2 id; 0 is the main camera on virtually all phones).
  const m = /camera2?\s+(\d+)\s*,\s*facing/.exec(l) ?? /camera\s+(\d+)/.exec(l);
  const index = m ? parseInt(m[1], 10) : undefined;
  // iOS virtual multi-lens devices ("Back Dual Wide Camera", "Back Triple Camera", "Back Dual Camera") switch
  // physical lenses automatically; WebKit normalises zoom so that 1 = the main wide lens.
  const virtual = /\b(dual|triple|quad)\b/.test(l);
  let kind: LensInfo['kind'] = 'unknown';
  if (virtual) kind = 'wide';
  else if (/ultra|0[.,]5\s*x?|\buw\b|super ?wide/.test(l)) kind = 'ultrawide';
  else if (/tele|periscope|zoom|\b([2-9]|10)(\.\d)?\s*x\b/.test(l)) kind = 'tele';
  else if (/wide|back camera|rear camera|\b1\s*x\b|main/.test(l)) kind = 'wide';
  return { rear, front, kind, focal35: FOCAL35[kind], virtual, index };
}

/** Rear cameras from an enumerateDevices() result, best "main wide" candidate first. Pure. */
export function lensesFromDevices(devices: Array<{ kind: string; deviceId: string; label: string }>): LensInfo[] {
  const vids = devices.filter((d) => d.kind === 'videoinput' && d.label);
  const cls = vids.map((d) => ({ d, c: classifyLens(d.label) }));
  let rear = cls.filter((x) => x.c.rear);
  // Desktop / webcams: nothing says "back" — offer every non-front camera rather than nothing.
  if (!rear.length) rear = cls.filter((x) => !x.c.front);
  if (!rear.length) rear = cls;
  // Android: labels carry no lens type. The lowest-index back camera is the main one.
  const unknownIdx = rear.filter((x) => x.c.kind === 'unknown' && x.c.index !== undefined).map((x) => x.c.index as number);
  const hasWide = rear.some((x) => x.c.kind === 'wide');
  const minIdx = unknownIdx.length ? Math.min(...unknownIdx) : undefined;
  const scored = rear.map((x) => {
    let kind = x.c.kind;
    if (kind === 'unknown' && !hasWide && x.c.index !== undefined && x.c.index === minIdx) kind = 'wide';
    const rank = (kind === 'wide' ? (x.c.virtual ? 1 : 0) : kind === 'unknown' ? 2 : kind === 'ultrawide' ? 3 : 4) * 100 + (x.c.index ?? 50);
    return { lens: { deviceId: x.d.deviceId, label: x.d.label, kind, focal35: FOCAL35[kind] } as LensInfo, rank };
  });
  scored.sort((a, b) => a.rank - b.rank);
  return scored.map((s) => s.lens);
}

/** Turn getUserMedia failures into something we can show the user. */
export function describeCameraError(err: unknown): Error {
  const name = (err as any)?.name ?? '';
  const raw = (err as any)?.message ?? String(err);
  let msg: string;
  switch (name) {
    case 'NotAllowedError': case 'PermissionDeniedError': case 'SecurityError': case 'PermissionDismissedError':
      msg = 'Camera access was denied. Allow camera access for this site in your browser settings, then try again.'; break;
    case 'NotFoundError': case 'DevicesNotFoundError':
      msg = 'No camera was found on this device.'; break;
    case 'NotReadableError': case 'TrackStartError': case 'AbortError':
      msg = 'The camera is in use by another app or could not be started. Close other camera apps and try again.'; break;
    case 'OverconstrainedError': case 'ConstraintNotSatisfiedError':
      msg = 'This camera does not support the requested settings.'; break;
    default:
      msg = `Could not start the camera (${raw}).`;
  }
  const e = new Error(msg);
  (e as any).cause = err;
  e.name = name || 'CameraError';
  return e;
}

const RES = { max: [3840, 2160], '1080p': [1920, 1080], '720p': [1280, 720] } as const;

export class CameraSession {
  onStateChange?: (s: CameraState) => void;
  /** The track ended on its own (camera unplugged, permission revoked, iOS killed it in the background). Call start() again. */
  onEnded?: () => void;

  private stream: MediaStream | null = null;
  private track: MediaStreamTrack | null = null;
  private _state: CameraState | null = null;
  private lens: LensInfo | undefined;
  private lastOpts: CameraStartOptions = {};
  private imageCapture: any = null;
  private generation = 0;
  private readonly onResize = () => this.refreshState();

  constructor(private readonly video: HTMLVideoElement) {}

  get state(): CameraState | null { return this._state; }
  /** The live stream (e.g. to hand to WebCodecs / a second preview). */
  get mediaStream(): MediaStream | null { return this.stream; }
  get videoTrack(): MediaStreamTrack | null { return this.track; }

  async start(opts: CameraStartOptions = {}): Promise<CameraState> {
    this.stop();
    const gen = ++this.generation;
    this.lastOpts = { ...opts };
    if (typeof window !== 'undefined' && !window.isSecureContext) {
      throw new Error('The camera only works on a secure (https) page. Open this app via https:// or localhost.');
    }
    const md = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    if (!md || typeof md.getUserMedia !== 'function') {
      throw new Error('This browser does not support camera access.');
    }

    let stream = await this.open(opts, opts.deviceId);
    if (gen !== this.generation) { stopStream(stream); throw new Error('Camera start was cancelled.'); }
    let track = stream.getVideoTracks()[0];

    // Labels are only available after permission: now find the main wide lens and re-open on it if the
    // browser's default "environment" pick was something else (common on multi-camera Android).
    let lenses: LensInfo[] = [];
    try { lenses = await this.listLenses(); } catch { /* ignore */ }
    const currentId = safeSettings(track).deviceId;
    let lens = lenses.find((l) => l.deviceId === currentId);
    if (!opts.deviceId && lenses.length > 1 && detectPlatform() !== 'desktop') {
      const best = lenses[0];
      const facing = safeSettings(track).facingMode;
      // Auto-switching virtual multi-lens devices change intrinsics behind our back: prefer the plain main camera.
      const currentOk = lens && lens.kind === 'wide' && !classifyLens(lens.label).virtual && facing !== 'user';
      if (best.kind === 'wide' && best.deviceId !== currentId && !currentOk) {
        stopStream(stream);                         // Android cannot open two cameras at once
        try {
          stream = await this.open(opts, best.deviceId);
          lens = best;
        } catch {
          stream = await this.open(opts, undefined); // whatever worked the first time
          lens = lenses.find((l) => l.deviceId === safeSettings(stream.getVideoTracks()[0]).deviceId);
        }
        if (gen !== this.generation) { stopStream(stream); throw new Error('Camera start was cancelled.'); }
        track = stream.getVideoTracks()[0];
      }
    }
    if (!lens) {
      const c = classifyLens(track.label || '');
      lens = { deviceId: safeSettings(track).deviceId ?? '', label: track.label || 'Camera', kind: c.kind, focal35: c.focal35 };
    }

    this.stream = stream;
    this.track = track;
    this.lens = lens;
    this.imageCapture = null;
    track.addEventListener('ended', () => { if (this.track === track) { try { this.onEnded?.(); } catch { /* ignore */ } } });

    if ((opts.preferResolution ?? 'max') === 'max') await this.tryFullSensorMode(track);
    await this.applyContinuousModes(track);

    // iOS Safari requirements: playsinline + muted (+ autoplay), set as attributes AND properties.
    const v = this.video;
    v.setAttribute('playsinline', ''); v.setAttribute('webkit-playsinline', ''); v.setAttribute('muted', ''); v.setAttribute('autoplay', '');
    v.playsInline = true; v.muted = true; v.autoplay = true;
    v.srcObject = stream;
    v.addEventListener('resize', this.onResize);
    try { await v.play(); } catch { /* autoplay may need a gesture; metadata still arrives */ }
    await waitForDimensions(v);
    if (gen !== this.generation) throw new Error('Camera start was cancelled.');
    return this.refreshState()!;
  }

  stop(): void {
    this.generation++;
    this.video.removeEventListener('resize', this.onResize);
    if (this.stream) stopStream(this.stream);
    if (this.video.srcObject === this.stream) { try { this.video.srcObject = null; } catch { /* ignore */ } }
    this.stream = null; this.track = null; this.imageCapture = null; this._state = null; this.lens = undefined;
  }

  /** Rear cameras only (best main-lens candidate first). Empty until camera permission has been granted (labels are hidden before). */
  async listLenses(): Promise<LensInfo[]> {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return lensesFromDevices(devices);
    } catch { return []; }
  }

  async switchLens(deviceId: string): Promise<CameraState> {
    return this.start({ ...this.lastOpts, deviceId });
  }

  /** Zoom in the track's own units (see state.zoom min/max). Clamped. No-op if unsupported. */
  async setZoom(z: number): Promise<void> {
    const zc = this._state?.zoom;
    if (!this.track || !zc) return;
    let v = Math.max(zc.min, Math.min(zc.max, z));
    if (zc.step > 0) v = Math.max(zc.min, Math.min(zc.max, zc.min + Math.round((v - zc.min) / zc.step) * zc.step));
    await this.applyAdvanced({ zoom: v });
    this.refreshState();
  }

  async setTorch(on: boolean): Promise<void> {
    if (!this.track || !this._state?.torchAvailable) return;
    await this.applyAdvanced({ torch: on });
    this.refreshState();
  }

  async setExposureCompensation(v: number): Promise<void> {
    const ec = this._state?.exposureCompensation;
    if (!this.track || !ec) return;
    await this.applyAdvanced({ exposureCompensation: Math.max(ec.min, Math.min(ec.max, v)) });
    this.refreshState();
  }

  /**
   * Tap-to-focus/expose where supported (pointsOfInterest), x,y normalised 0..1 in the displayed frame.
   * Resolves false if unsupported. Focus/exposure stay in 'single-shot' afterwards; call resetFocus() to go back to continuous.
   */
  async focusAt(x: number, y: number): Promise<boolean> {
    const track = this.track;
    if (!track) return false;
    const caps: any = safeCaps(track);
    const supported: any = safe(() => navigator.mediaDevices.getSupportedConstraints(), {});
    if (!('pointsOfInterest' in caps) && !supported.pointsOfInterest) return false;
    const pt = { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, y)) };
    if (!(await this.applyAdvanced({ pointsOfInterest: [pt] }))) return false;
    const pick = (modes: unknown) => Array.isArray(modes) ? (modes.includes('single-shot') ? 'single-shot' : modes.includes('continuous') ? 'continuous' : undefined) : undefined;
    const fm = pick(caps.focusMode), em = pick(caps.exposureMode);
    if (fm) await this.applyAdvanced({ focusMode: fm });
    if (em) await this.applyAdvanced({ exposureMode: em });
    return true;
  }

  /** Back to continuous auto focus / exposure / white balance after focusAt(). */
  async resetFocus(): Promise<void> {
    if (this.track) await this.applyContinuousModes(this.track);
  }

  /** Current video frame as ImageBitmap (full stream resolution unless maxSize is given; fast — for live analysis). */
  grabFrame(maxSize?: number): Promise<ImageBitmap> {
    if (!this.track) return Promise.reject(new Error('Camera is not running.'));
    return videoToBitmap(this.video, maxSize);
  }

  /** Lens focal multiplier from the current zoom (1 when zoom is unsupported). */
  get zoomFactor(): number {
    const z = this._state?.zoom;
    if (!z || !(z.value > 0)) return 1;
    // Android/iOS report zoom as a ratio with 1 = the lens's native view (min may be <1 on virtual devices).
    // Some drivers use arbitrary units starting above 1 (e.g. 100..400): normalise by min then.
    const base = z.min > 1 ? z.min : 1;
    return z.value / base;
  }

  /** Intrinsics guess for an image of the given size taken with the current lens + zoom (defaults to the stream size). */
  intrinsicsFor(width?: number, height?: number): Intrinsics {
    const w = width ?? this.video.videoWidth, h = height ?? this.video.videoHeight;
    return intrinsicsFromFocal35(this.lens?.focal35 ?? FOCAL35.unknown, w, h, this.zoomFactor);
  }

  /**
   * Best quality still: ImageCapture.takePhoto() at max photo resolution when available (Android Chrome),
   * else the full-res video frame. `preferVideoFrame` skips takePhoto (instant, no shutter lag / preview stall).
   */
  async captureStill(opts: { preferVideoFrame?: boolean; jpegQuality?: number } = {}): Promise<StillCapture> {
    const track = this.track;
    if (!track) throw new Error('Camera is not running.');
    const vw = this.video.videoWidth, vh = this.video.videoHeight;

    if (!opts.preferVideoFrame && typeof (globalThis as any).ImageCapture === 'function') {
      try {
        const ic = this.imageCapture ?? (this.imageCapture = new (globalThis as any).ImageCapture(track));
        let settings: any = undefined;
        try {
          const pc: any = await withTimeout(ic.getPhotoCapabilities(), 2000, 'photo capabilities');
          if (pc?.imageWidth?.max && pc?.imageHeight?.max) settings = { imageWidth: pc.imageWidth.max, imageHeight: pc.imageHeight.max };
        } catch { /* use defaults */ }
        let blob: Blob;
        try {
          blob = await withTimeout<Blob>(ic.takePhoto(settings), 6000, 'takePhoto');
        } catch (e) {
          if (!settings) throw e;
          blob = await withTimeout<Blob>(ic.takePhoto(), 6000, 'takePhoto');
        }
        const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
        // Callers store `blob` as the frame image: guarantee a JPEG (some drivers hand back PNG).
        if (!/jpe?g/i.test(blob.type)) blob = await canvasToBlob(drawToCanvas(bitmap, bitmap.width, bitmap.height), 'image/jpeg', opts.jpegQuality ?? 0.95);
        // Guard: the photo must be oriented like the preview (else upCam from the sensors would not match it)
        // and must not be smaller than the video frame we could have used instead.
        const sameOrientation = (bitmap.width >= bitmap.height) === (vw >= vh);
        if (sameOrientation && bitmap.width * bitmap.height >= vw * vh * 0.9) {
          return {
            bitmap, blob, width: bitmap.width, height: bitmap.height,
            intrinsics: this.intrinsicsFor(bitmap.width, bitmap.height), source: 'takePhoto',
          };
        }
        bitmap.close();
      } catch { this.imageCapture = null; /* fall back to the video frame */ }
    }

    if (!vw || !vh) throw new Error('Camera has no picture yet.');
    const canvas = drawToCanvas(this.video, vw, vh);
    const blob = await canvasToBlob(canvas, 'image/jpeg', opts.jpegQuality ?? 0.95);
    const bitmap = await createImageBitmap(canvas);
    return { bitmap, blob, width: vw, height: vh, intrinsics: this.intrinsicsFor(vw, vh), source: 'videoFrame' };
  }

  /** Record video (mp4/h264 on Safari, webm/vp9 elsewhere, high bitrate). Throws if the camera is not running or recording is unsupported. */
  startRecording(opts: { videoBitsPerSecond?: number } = {}): { stop(): Promise<Blob>; readonly elapsedMs: number; readonly mimeType: string } {
    const stream = this.stream;
    if (!stream) throw new Error('Camera is not running.');
    if (typeof MediaRecorder === 'undefined') throw new Error('Video recording is not supported in this browser.');
    const mime = pickRecorderMimeType();
    const px = (this.video.videoWidth || 1920) * (this.video.videoHeight || 1080);
    // ~0.2 bit/pixel/frame at 30 fps: 1080p ≈ 12 Mbit/s, 4K ≈ 40 Mbit/s (cap).
    const bps = opts.videoBitsPerSecond ?? Math.round(Math.max(6e6, Math.min(40e6, px * 30 * 0.2)));
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(stream, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: bps });
    } catch {
      rec = new MediaRecorder(stream);
    }
    const chunks: Blob[] = [];
    let error: unknown = null;
    const t0 = performance.now();
    let tEnd: number | null = null;
    rec.addEventListener('dataavailable', (e) => { if (e.data && e.data.size) chunks.push(e.data); });
    rec.addEventListener('error', (e: any) => { error = e?.error ?? new Error('Recording failed'); });
    const stopped = new Promise<void>((resolve) => rec.addEventListener('stop', () => { tEnd ??= performance.now(); resolve(); }));
    rec.start(1000);
    let result: Promise<Blob> | null = null;
    return {
      get elapsedMs() { return (tEnd ?? performance.now()) - t0; },
      get mimeType() { return rec.mimeType || mime || ''; },
      stop(): Promise<Blob> {
        if (result) return result;
        tEnd = performance.now();
        result = (async () => {
          if (rec.state !== 'inactive') { try { rec.stop(); } catch { /* already stopped */ } }
          await stopped;
          if (!chunks.length) throw (error instanceof Error ? error : new Error('The recording is empty.'));
          const type = (rec.mimeType || mime || chunks[0].type || 'video/mp4').split(';')[0];
          return new Blob(chunks, { type });
        })();
        return result;
      },
    };
  }

  /* ------------------------------------------------------------------ */

  private async open(opts: CameraStartOptions, deviceId: string | undefined): Promise<MediaStream> {
    const [w, h] = RES[opts.preferResolution ?? 'max'];
    const supported: any = safe(() => navigator.mediaDevices.getSupportedConstraints(), {});
    const who: MediaTrackConstraints = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } };
    const res: MediaTrackConstraints = { width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 30 } };
    const extras: any = {};
    // Native sensor modes only (no browser crop/scale) so that the field of view matches our intrinsics model.
    if (supported.resizeMode) extras.resizeMode = { ideal: 'none' };
    // Chrome needs zoom requested up front for the pan-tilt-zoom permission on desktop; harmless on Android.
    if (supported.zoom && detectPlatform() !== 'ios') extras.zoom = true;
    const audio = !!opts.audio;
    const ladder: MediaStreamConstraints[] = [
      { video: { ...who, ...res, ...extras }, audio },
      { video: { ...who, ...res }, audio },
      { video: { ...who, width: { ideal: 1280 }, height: { ideal: 720 } }, audio },
      { video: { ...who }, audio },
    ];
    if (deviceId) ladder.push({ video: { facingMode: { ideal: 'environment' } }, audio });
    ladder.push({ video: true, audio });
    if (audio) ladder.push({ video: { ...who, ...res }, audio: false }, { video: true, audio: false });

    let lastErr: unknown = null;
    for (const c of ladder) {
      try {
        const s = await navigator.mediaDevices.getUserMedia(c);
        if (s.getVideoTracks().length) return s;
        stopStream(s);
      } catch (err) {
        lastErr = err;
        const name = (err as any)?.name;
        // Only constraint problems (and flaky device starts) are worth retrying with a simpler request.
        // A denied permission is final — unless audio was requested, where the mic may be the thing denied.
        if ((name === 'NotAllowedError' || name === 'SecurityError') && !audio) break;
        if (name === 'NotFoundError' && !deviceId && !audio && c.video === true) break;
      }
    }
    throw describeCameraError(lastErr);
  }

  /** If the sensor offers a larger 4:3 video mode than what we got (full field of view), switch to it; revert on trouble. */
  private async tryFullSensorMode(track: MediaStreamTrack): Promise<void> {
    try {
      const caps: any = safeCaps(track);
      const s = safeSettings(track);
      const cw = caps.width?.max, ch = caps.height?.max;
      if (!cw || !ch || !s.width || !s.height) return;
      const capL = Math.max(cw, ch), capS = Math.min(cw, ch);
      const curL = Math.max(s.width, s.height), curS = Math.min(s.width, s.height);
      if (curL / curS < 1.4) return;                       // already 4:3-ish
      if (capS < capL * 0.74) return;                      // sensor modes are not 4:3
      const L = Math.min(capL, 4032), S = Math.round((L * 3) / 4);
      if (L * S <= curL * curS * 1.05) return;             // no gain
      const portrait = s.height > s.width;
      const before = { width: s.width, height: s.height };
      await track.applyConstraints({
        width: { ideal: portrait ? S : L }, height: { ideal: portrait ? L : S }, frameRate: { ideal: 30 },
        ...(safe(() => (navigator.mediaDevices.getSupportedConstraints() as any).resizeMode, false) ? { resizeMode: { ideal: 'none' } } as any : {}),
      });
      const a = safeSettings(track);
      // Keep it only if it is really a bigger frame at a usable frame rate.
      if (!a.width || !a.height || a.width * a.height < before.width * before.height || (a.frameRate !== undefined && a.frameRate < 14)) {
        await track.applyConstraints({ width: { ideal: before.width }, height: { ideal: before.height }, frameRate: { ideal: 30 } });
      }
    } catch { /* keep what we have */ }
  }

  private async applyContinuousModes(track: MediaStreamTrack): Promise<void> {
    const caps: any = safeCaps(track);
    for (const key of ['focusMode', 'exposureMode', 'whiteBalanceMode']) {
      const modes = caps[key];
      if (Array.isArray(modes) && modes.includes('continuous')) await this.applyAdvanced({ [key]: 'continuous' }, track);
    }
  }

  /** applyConstraints({advanced:[…]}) that never throws. */
  private async applyAdvanced(set: Record<string, unknown>, track: MediaStreamTrack | null = this.track): Promise<boolean> {
    if (!track) return false;
    try {
      await track.applyConstraints({ advanced: [set as MediaTrackConstraintSet] });
      return true;
    } catch { return false; }
  }

  private refreshState(): CameraState | null {
    const track = this.track;
    if (!track) return null;
    const caps: any = safeCaps(track);
    const s: any = safeSettings(track);
    const range = (c: any, v: any) => (c && typeof c.min === 'number' && typeof c.max === 'number' && c.max > c.min)
      ? { min: c.min, max: c.max, step: typeof c.step === 'number' ? c.step : 0, value: typeof v === 'number' ? v : Math.max(c.min, Math.min(c.max, 1)) }
      : undefined;
    const state: CameraState = {
      width: this.video.videoWidth || s.width || 0,
      height: this.video.videoHeight || s.height || 0,
      torchAvailable: caps.torch === true || (Array.isArray(caps.torch) && caps.torch.includes(true)),
    };
    if (typeof s.frameRate === 'number') state.frameRate = s.frameRate;
    if (this.lens) state.lens = this.lens;
    const zoom = range(caps.zoom, s.zoom);
    if (zoom) state.zoom = zoom;
    if (state.torchAvailable) state.torch = !!s.torch;
    if (Array.isArray(caps.focusMode) && caps.focusMode.length) state.focusModes = [...caps.focusMode];
    const ec = range(caps.exposureCompensation, s.exposureCompensation);
    if (ec) { if (typeof s.exposureCompensation !== 'number') ec.value = Math.max(ec.min, Math.min(ec.max, 0)); state.exposureCompensation = ec; }
    this._state = state;
    try { this.onStateChange?.(state); } catch (err) { console.error('[capture] onStateChange handler threw', err); }
    return state;
  }
}

function safe<T>(f: () => T, fallback: T): T { try { return f(); } catch { return fallback; } }
function safeCaps(track: MediaStreamTrack): MediaTrackCapabilities {
  return safe(() => (typeof track.getCapabilities === 'function' ? track.getCapabilities() : {}), {} as MediaTrackCapabilities);
}
function safeSettings(track: MediaStreamTrack): MediaTrackSettings {
  return safe(() => track.getSettings(), {} as MediaTrackSettings);
}
function stopStream(s: MediaStream): void {
  for (const t of s.getTracks()) { try { t.stop(); } catch { /* ignore */ } }
}

function waitForDimensions(v: HTMLVideoElement, timeoutMs = 10000): Promise<void> {
  if (v.videoWidth > 0 && v.videoHeight > 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const evs = ['loadedmetadata', 'loadeddata', 'resize', 'playing', 'timeupdate'];
    const done = (ok: boolean) => {
      clearTimeout(timer); clearInterval(poll);
      evs.forEach((e) => v.removeEventListener(e, check));
      ok ? resolve() : reject(new Error('The camera started but produced no picture. Try again.'));
    };
    const check = () => { if (v.videoWidth > 0 && v.videoHeight > 0) done(true); };
    evs.forEach((e) => v.addEventListener(e, check));
    const poll = setInterval(check, 100);
    const timer = setTimeout(() => done(false), timeoutMs);
  });
}
