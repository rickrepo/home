/**
 * Turns a live stream of camera frames into a walk-through recording: every frame feeds the feature tracker
 * (small grayscale image), and whenever the view has changed enough a sharp full-colour keyframe is kept.
 * Source-agnostic so the same code is driven by the camera on a phone and by a recorded sequence in tests.
 */
import type { Intrinsics } from '../core/types';
import { tracker, type PushStatus, type WalkKeyframe, type WalkRecording } from './pipeline';

export const TRACK_SIDE = 480;      // long side of tracking images
export const KEYFRAME_SIDE = 1280;  // long side of stored colour keyframes
export const MAX_KEYFRAMES = 140;   // small rooms for now: bounds memory on a phone
const MIN_KF_GAP = 0.3;             // seconds

export type WalkHint = 'ok' | 'slow-down' | 'lost' | 'low-texture' | 'full';
export interface WalkStatus { frames: number; keyframes: number; health: number; tracked: number; hint: WalkHint; time: number }

function angleBetween(a: number[], b: number[]): number {
  let tr = 0;
  for (let i = 0; i < 9; i++) tr += a[i] * b[i];
  return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
}

export class WalkRecorder {
  private small = document.createElement('canvas');
  private big = document.createElement('canvas');
  private busy = false;
  private started = false;
  private keyframes: WalkKeyframe[] = [];
  private pendingBlobs: Promise<void>[] = [];
  private frames = 0;
  private flowSinceKf = 0;
  private lastKfTime = -1e9;
  private lastKfRot: number[] | undefined;
  private lastTime = 0;
  private last: PushStatus | null = null;
  status: WalkStatus = { frames: 0, keyframes: 0, health: 1, tracked: 0, hint: 'ok', time: 0 };

  async begin(): Promise<void> { await tracker.begin(); this.started = true; }
  get isBusy() { return this.busy; }
  get count() { return this.keyframes.length; }

  /**
   * Offer one frame. Returns immediately (dropping the frame) when the tracker is still busy with the last one.
   * `intrinsics` describe the source at sw×sh. `angularSpeed` (rad/s) lets blurry moments be skipped as keyframes.
   */
  async offer(src: CanvasImageSource, sw: number, sh: number, time: number, intrinsics: Intrinsics, rotation?: number[], angularSpeed = 0): Promise<WalkStatus> {
    if (!this.started || this.busy) return this.status;
    this.busy = true;
    try {
      const s = TRACK_SIDE / Math.max(sw, sh);
      const tw = Math.round(sw * s), th = Math.round(sh * s);
      if (this.small.width !== tw || this.small.height !== th) { this.small.width = tw; this.small.height = th; }
      const sctx = this.small.getContext('2d', { willReadFrequently: true })!;
      sctx.drawImage(src, 0, 0, tw, th);

      // keyframe decision (uses motion accumulated up to the previous frame)
      const full = this.keyframes.length >= MAX_KEYFRAMES;
      const gap = time - this.lastKfTime;
      const turned = rotation && this.lastKfRot ? angleBetween(rotation, this.lastKfRot) : 0;
      const moved = this.flowSinceKf / tw;
      const losing = this.last ? this.last.health < 0.55 : false;
      const wants = this.keyframes.length === 0 || (gap >= MIN_KF_GAP && (moved >= 0.07 || turned >= 0.14 || losing || gap >= 2.5));
      const sharp = angularSpeed < 1.0 || moved >= 0.16 || gap >= 1.2;
      const isKf = !full && wants && sharp;

      if (isKf) {
        const ks = Math.min(1, KEYFRAME_SIDE / Math.max(sw, sh));
        const kw = Math.round(sw * ks), kh = Math.round(sh * ks);
        if (this.big.width !== kw || this.big.height !== kh) { this.big.width = kw; this.big.height = kh; }
        this.big.getContext('2d')!.drawImage(src, 0, 0, kw, kh);
        const kf: WalkKeyframe = { image: null as unknown as Blob, width: kw, height: kh, rotation, time,
          intrinsics: { width: kw, height: kh, fx: intrinsics.fx * ks, fy: intrinsics.fy * ks, cx: intrinsics.cx * ks, cy: intrinsics.cy * ks } };
        this.keyframes.push(kf);
        // toBlob is asynchronous but snapshots the canvas immediately
        this.pendingBlobs.push(new Promise<void>((res, rej) => this.big.toBlob((b) => { if (b) { kf.image = b; res(); } else rej(new Error('Could not encode a frame')); }, 'image/jpeg', 0.9)));
        this.lastKfTime = time; this.lastKfRot = rotation; this.flowSinceKf = 0;
      }

      const rgba = sctx.getImageData(0, 0, tw, th).data;
      const gray = new Uint8Array(tw * th);
      for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
      const ti: Intrinsics = { width: tw, height: th, fx: intrinsics.fx * s, fy: intrinsics.fy * s, cx: intrinsics.cx * s, cy: intrinsics.cy * s };
      const r = await tracker.push({ width: tw, height: th, data: gray }, isKf, rotation, ti);
      this.last = r;
      this.frames++;
      if (!isKf) this.flowSinceKf += r.medianFlow;
      const dt = Math.max(1e-3, time - this.lastTime); this.lastTime = time;
      const speed = r.medianFlow / tw / dt; // image widths per second
      const hint: WalkHint = full ? 'full' : r.health < 0.25 ? (r.tracked < 40 ? 'low-texture' : 'lost') : (speed > 0.9 || angularSpeed > 1.2) ? 'slow-down' : 'ok';
      this.status = { frames: this.frames, keyframes: this.keyframes.length, health: r.health, tracked: r.tracked, hint, time };
      return this.status;
    } finally { this.busy = false; }
  }

  async finish(): Promise<WalkRecording> {
    this.started = false;
    while (this.busy) await new Promise((r) => setTimeout(r, 20));
    await Promise.all(this.pendingBlobs);
    await tracker.end();
    return { keyframes: this.keyframes, duration: this.lastTime, frames: this.frames };
  }
}
