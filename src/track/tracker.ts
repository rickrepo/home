/**
 * Live 2-D feature tracker: Shi–Tomasi corners (grid bucketed) followed with pyramidal Lucas–Kanade and a
 * forward–backward check. Cheap enough to run on every preview frame while the user films.
 */
import type { GrayImage, Intrinsics } from '../core/types';
import type { Track, TrackSet } from '../core/walk';
import { defaultIntrinsics, scaleIntrinsics } from '../geometry/camera';
import { buildPyramid, cornerScores, lkTrack, pickCorners, LK_RADIUS, type CornerScratch, type LKResult, type Pyramid } from './image';

/** TrackSet plus what the offline solver needs for relocalisation / loop closure. */
export interface WalkTrackSet extends TrackSet {
  /** Tracking-resolution gray image of every keyframe (index = keyframe index). Used for descriptor matching. */
  keyframeGray?: GrayImage[];
  /** Per keyframe: number of features that were alive (tracked from the previous frame) when it was taken. */
  keyframeTracked?: number[];
  /** Per keyframe: smallest survival ratio (0..1) of any frame-to-frame step since the previous keyframe. */
  keyframeSurvival?: number[];
}

export interface FeatureTrackerOptions {
  /** Maximum simultaneously tracked features (default 400). */
  maxFeatures?: number;
  /** Keep keyframe gray images in the TrackSet for loop closure (default true; ~170 kB per keyframe at 480×360). */
  keepKeyframeImages?: boolean;
  /** Forward–backward tolerance in pixels (default 1). */
  fbThreshold?: number;
}

export interface PushResult {
  tracked: number;
  added: number;
  medianFlow: number;
  keyframeIndex: number | null;
}

const PYR_LEVELS = 4;
const MAX_RESIDUAL = 22;

export class FeatureTracker {
  private maxFeatures: number;
  private keepImages: boolean;
  private fbThr: number;
  private prev: Pyramid | null = null;
  private prevRot: number[] | null = null;
  private w = 0;
  private h = 0;
  // live features (index coordinates: centre of pixel i at i)
  private fx: Float32Array;
  private fy: Float32Array;
  private fid: Int32Array;
  private n = 0;
  private tracksObs: { kf: number; x: number; y: number }[][] = [];
  private kfCount = 0;
  private kfGray: GrayImage[] = [];
  private kfTracked: number[] = [];
  private kfSurvival: number[] = [];
  private minSurvival = 1;
  private scratch: CornerScratch | undefined;
  private _health = 0;
  private lk: LKResult = { x: 0, y: 0, err: 0, ok: false };
  private flowBuf: Float32Array;
  private frame = 0;

  constructor(opts: FeatureTrackerOptions = {}) {
    this.maxFeatures = Math.max(16, opts.maxFeatures ?? 400);
    this.keepImages = opts.keepKeyframeImages !== false;
    this.fbThr = opts.fbThreshold ?? 1;
    this.fx = new Float32Array(this.maxFeatures);
    this.fy = new Float32Array(this.maxFeatures);
    this.fid = new Int32Array(this.maxFeatures);
    this.flowBuf = new Float32Array(this.maxFeatures);
  }

  /** 0..1 tracking-health score for UI feedback (1 = plenty of features surviving frame to frame). */
  get health(): number {
    return this._health;
  }
  /** Number of live tracks right now. */
  get liveTracks(): number {
    return this.n;
  }
  /** Current live feature positions (project pixel convention), for UI overlays. */
  livePoints(): Float32Array {
    const o = new Float32Array(this.n * 2);
    for (let i = 0; i < this.n; i++) {
      o[2 * i] = this.fx[i] + 0.5;
      o[2 * i + 1] = this.fy[i] + 0.5;
    }
    return o;
  }

  push(gray: GrayImage, isKeyframe: boolean, rotationHint?: number[], intrinsics?: Intrinsics): PushResult {
    const w = gray.width;
    const h = gray.height;
    if (this.prev && (w !== this.w || h !== this.h)) {
      // resolution changed mid-capture: restart tracking (tracks so far are kept)
      this.prev = null;
      this.n = 0;
    }
    this.w = w;
    this.h = h;
    const img: GrayImage = { width: w, height: h, data: gray.data.slice() };
    const pyr = buildPyramid(img, PYR_LEVELS);
    let tracked = 0;
    let medianFlow = 0;
    const before = this.n;
    if (this.prev && this.n > 0) {
      // --- predict where features went
      let H: number[] | null = null;
      if (rotationHint && this.prevRot) {
        const k = intrinsics ? scaleIntrinsics(intrinsics, w, h) : defaultIntrinsics(w, h);
        H = rotationHomography(this.prevRot, rotationHint, k);
      }
      let sx = 0;
      let sy = 0;
      if (!H) {
        const sh = coarseShift(this.prev, pyr);
        sx = sh[0];
        sy = sh[1];
      }
      const top = pyr.levels.length - 1;
      const lk = this.lk;
      const border = LK_RADIUS + 3;
      let m = 0;
      for (let i = 0; i < this.n; i++) {
        const ax = this.fx[i];
        const ay = this.fy[i];
        let gx = ax + sx;
        let gy = ay + sy;
        if (H) {
          const px = ax + 0.5;
          const py = ay + 0.5;
          const zz = H[6] * px + H[7] * py + H[8];
          if (zz > 1e-6) {
            gx = (H[0] * px + H[1] * py + H[2]) / zz - 0.5;
            gy = (H[3] * px + H[4] * py + H[5]) / zz - 0.5;
          }
        }
        if (gx < -40 || gy < -40 || gx > w + 40 || gy > h + 40) continue;
        lkTrack(this.prev, pyr, ax, ay, gx, gy, top, lk);
        if (!lk.ok || lk.err > MAX_RESIDUAL) continue;
        const bx = lk.x;
        const by = lk.y;
        if (bx < border || by < border || bx > w - 1 - border || by > h - 1 - border) continue;
        // forward–backward check on the two finest levels
        lkTrack(pyr, this.prev, bx, by, ax, ay, 1, lk, 8);
        if (!lk.ok) continue;
        const ex = lk.x - ax;
        const ey = lk.y - ay;
        if (ex * ex + ey * ey > this.fbThr * this.fbThr) continue;
        this.flowBuf[m] = Math.hypot(bx - ax, by - ay);
        this.fx[m] = bx;
        this.fy[m] = by;
        this.fid[m] = this.fid[i];
        m++;
      }
      this.n = m;
      this.dedupe();
      tracked = this.n;
      if (m > 0) {
        const f = this.flowBuf.slice(0, m).sort();
        medianFlow = f[m >> 1];
      }
    }
    const survival = before > 0 ? tracked / before : this.frame === 0 ? 1 : 0;
    if (survival < this.minSurvival) this.minSurvival = survival;

    // --- top up with new corners where coverage is thin
    let added = 0;
    if (this.n < this.maxFeatures * 0.9 || isKeyframe) added = this.detect(img);

    let keyframeIndex: number | null = null;
    if (isKeyframe) {
      keyframeIndex = this.kfCount++;
      for (let i = 0; i < this.n; i++) {
        this.tracksObs[this.fid[i]].push({ kf: keyframeIndex, x: this.fx[i] + 0.5, y: this.fy[i] + 0.5 });
      }
      if (this.keepImages) this.kfGray.push(img);
      this.kfTracked.push(tracked);
      this.kfSurvival.push(this.minSurvival);
      this.minSurvival = 1;
    }
    const fill = Math.min(1, tracked / (0.5 * this.maxFeatures));
    const h0 = this.frame === 0 ? Math.min(1, this.n / (0.5 * this.maxFeatures)) : fill * Math.min(1, survival / 0.7);
    this._health = this.frame === 0 ? h0 : 0.5 * this._health + 0.5 * h0;
    this.prev = pyr;
    this.prevRot = rotationHint ? rotationHint.slice() : null;
    this.frame++;
    return { tracked, added, medianFlow, keyframeIndex };
  }

  /** Drop the younger of two features that converged onto the same spot. */
  private dedupe(): void {
    const cell = 4;
    const cols = Math.ceil(this.w / cell);
    const rows = Math.ceil(this.h / cell);
    const grid = new Int32Array(cols * rows).fill(-1);
    let m = 0;
    for (let i = 0; i < this.n; i++) {
      const c = ((this.fy[i] / cell) | 0) * cols + ((this.fx[i] / cell) | 0);
      const j = grid[c];
      if (j >= 0) {
        // keep the older track (smaller id)
        if (this.fid[i] < this.fid[j]) {
          this.fx[j] = this.fx[i];
          this.fy[j] = this.fy[i];
          this.fid[j] = this.fid[i];
          this.flowBuf[j] = this.flowBuf[i];
        }
        continue;
      }
      grid[c] = m;
      this.fx[m] = this.fx[i];
      this.fy[m] = this.fy[i];
      this.fid[m] = this.fid[i];
      this.flowBuf[m] = this.flowBuf[i];
      m++;
    }
    this.n = m;
  }

  private detect(img: GrayImage): number {
    const want = this.maxFeatures - this.n;
    if (want <= 0) return 0;
    const w = img.width;
    const h = img.height;
    this.scratch = cornerScores(img, this.scratch);
    const cell = Math.max(8, Math.floor(Math.sqrt((w * h) / this.maxFeatures) * 0.92));
    const cols = Math.ceil(w / cell);
    const rows = Math.ceil(h / cell);
    const occ = new Uint8Array(cols * rows);
    for (let i = 0; i < this.n; i++) occ[((this.fy[i] / cell) | 0) * cols + ((this.fx[i] / cell) | 0)] = 1;
    const corners = pickCorners(this.scratch.score, w, h, cell, want, 1.5, LK_RADIUS + 4, occ);
    for (const c of corners) {
      const id = this.tracksObs.length;
      this.tracksObs.push([]);
      this.fx[this.n] = c.x;
      this.fy[this.n] = c.y;
      this.fid[this.n] = id;
      this.n++;
    }
    return corners.length;
  }

  finish(): WalkTrackSet {
    const tracks: Track[] = [];
    for (const obs of this.tracksObs) if (obs.length >= 2) tracks.push({ obs });
    return {
      width: this.w,
      height: this.h,
      keyframes: this.kfCount,
      tracks,
      keyframeGray: this.keepImages ? this.kfGray : undefined,
      keyframeTracked: this.kfTracked,
      keyframeSurvival: this.kfSurvival,
    };
  }
}

/** Homography mapping pixels of the previous frame to the current one for a pure rotation (both camera-to-world). */
export function rotationHomography(Rprev: number[], Rcur: number[], k: Intrinsics): number[] {
  // x_cur ~ K · R_curᵀ · R_prev · K⁻¹ · x_prev
  const M = new Array<number>(9);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) M[r * 3 + c] = Rcur[r] * Rprev[c] + Rcur[3 + r] * Rprev[3 + c] + Rcur[6 + r] * Rprev[6 + c];
  // K·M
  const KM = [
    k.fx * M[0] + k.cx * M[6], k.fx * M[1] + k.cx * M[7], k.fx * M[2] + k.cx * M[8],
    k.fy * M[3] + k.cy * M[6], k.fy * M[4] + k.cy * M[7], k.fy * M[5] + k.cy * M[8],
    M[6], M[7], M[8],
  ];
  // ·K⁻¹
  const out = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    const a = KM[r * 3];
    const b = KM[r * 3 + 1];
    const c = KM[r * 3 + 2];
    out[r * 3] = a / k.fx;
    out[r * 3 + 1] = b / k.fy;
    out[r * 3 + 2] = c - (a * k.cx) / k.fx - (b * k.cy) / k.fy;
  }
  return out;
}

/** Global image shift (full-resolution pixels) from an exhaustive SAD search on the coarsest pyramid level. */
export function coarseShift(A: Pyramid, B: Pyramid): [number, number] {
  const l = Math.min(A.levels.length, B.levels.length) - 1;
  const a = A.levels[l];
  const b = B.levels[l];
  const w = a.width;
  const h = a.height;
  const R = Math.max(2, Math.min(8, Math.floor(Math.min(w, h) / 5)));
  let best = Infinity;
  let bx = 0;
  let by = 0;
  for (let dy = -R; dy <= R; dy++) {
    for (let dx = -R; dx <= R; dx++) {
      let s = 0;
      let cnt = 0;
      for (let y = R; y < h - R; y += 2) {
        const ra = y * w;
        const rb = (y + dy) * w + dx;
        for (let x = R; x < w - R; x += 2) {
          const d = a.data[ra + x] - b.data[rb + x];
          s += d < 0 ? -d : d;
          cnt++;
        }
      }
      // mild preference for small shifts
      const cost = s / Math.max(1, cnt) + 0.02 * (Math.abs(dx) + Math.abs(dy));
      if (cost < best) {
        best = cost;
        bx = dx;
        by = dy;
      }
    }
  }
  const s = 1 << l;
  return [bx * s, by * s];
}
