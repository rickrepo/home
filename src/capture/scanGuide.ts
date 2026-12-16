import { viewAngles, type Attitude } from './motion';

/** yaw/pitch in radians. yaw is relative to the first attitude fed to the guide, positive = turn right. pitch > 0 = looking up. */
export interface ScanTarget { yaw: number; pitch: number; captured: boolean }

export type ScanHint = 'hold-steady' | 'turn-left' | 'turn-right' | 'tilt-up' | 'tilt-down' | 'capturing' | 'done';

export interface ScanGuideOptions {
  /** Ring pitches in radians, in capture order. Default: horizon, lower (floor), upper (ceiling), spaced by vfov·(1−overlap). */
  rings?: number[];
  /** Fractional overlap between neighbouring shots. Default 0.35. */
  overlap?: number;
  /** Max angle (rad) between view centre and target to trigger capture. Default 0.12·min(hfov,vfov), clamped to 3°..10°. */
  tolerance?: number;
  /** rad/s below which the phone counts as steady. Default 0.12. */
  steadySpeed?: number;
  /** How long it must stay steady, ms. Default 150. */
  steadyMs?: number;
}

export interface ScanGuidance {
  current: { yaw: number; pitch: number };
  next: ScanTarget | null;
  shouldCapture: ScanTarget | null;
  coverage: number;
  hint: ScanHint;
}

const TAU = Math.PI * 2;
export function wrapAngle(a: number): number {
  a = (a + Math.PI) % TAU;
  if (a < 0) a += TAU;
  return a - Math.PI;
}

function angleBetween(y0: number, p0: number, y1: number, p1: number): number {
  const d = Math.sin(p0) * Math.sin(p1) + Math.cos(p0) * Math.cos(p1) * Math.cos(y0 - y1);
  return Math.acos(Math.max(-1, Math.min(1, d)));
}

/**
 * Guided room scan: the user stands in one place and rotates. Tracks which view directions have been
 * captured and tells the UI where to point next.
 */
export class ScanGuide {
  readonly targets: ScanTarget[] = [];
  readonly tolerance: number;
  private readonly steadySpeed: number;
  private readonly steadyMs: number;
  private readonly ringOf: number[] = [];
  private yaw0: number | null = null;
  private steadySince: number | null = null;

  constructor(hfov: number, vfov: number, opts: ScanGuideOptions = {}) {
    const overlap = Math.max(0, Math.min(0.8, opts.overlap ?? 0.35));
    const stepV = vfov * (1 - overlap);
    const maxPitch = 65 * Math.PI / 180;
    const rings = (opts.rings ?? [0, -stepV, stepV]).map((p) => Math.max(-maxPitch, Math.min(maxPitch, p)));
    rings.forEach((pitch, ri) => {
      // Horizontal angular footprint of a frame grows as 1/cos(pitch) in yaw terms.
      const stepH = Math.min(TAU, (hfov * (1 - overlap)) / Math.max(0.3, Math.cos(pitch)));
      const n = Math.max(1, Math.ceil(TAU / stepH - 1e-9));
      for (let i = 0; i < n; i++) {
        this.targets.push({ yaw: wrapAngle((i * TAU) / n), pitch, captured: false });
        this.ringOf.push(ri);
      }
    });
    const tolDefault = Math.max(3 * Math.PI / 180, Math.min(10 * Math.PI / 180, 0.12 * Math.min(hfov, vfov)));
    this.tolerance = opts.tolerance ?? tolDefault;
    this.steadySpeed = opts.steadySpeed ?? 0.12;
    this.steadyMs = opts.steadyMs ?? 150;
  }

  get coverage(): number {
    if (!this.targets.length) return 1;
    let n = 0;
    for (const t of this.targets) if (t.captured) n++;
    return n / this.targets.length;
  }

  markCaptured(t: ScanTarget): void {
    t.captured = true;
    this.steadySince = null;          // require a fresh steady period before the next shot
  }

  /** Forget progress (and the yaw reference). */
  reset(): void {
    for (const t of this.targets) t.captured = false;
    this.yaw0 = null;
    this.steadySince = null;
  }

  update(a: Attitude): ScanGuidance {
    const v = viewAngles(a.rotation);
    if (this.yaw0 === null) this.yaw0 = v.yaw;
    const current = { yaw: wrapAngle(v.yaw - this.yaw0), pitch: v.pitch };

    if (a.angularSpeed < this.steadySpeed) {
      if (this.steadySince === null) this.steadySince = a.timestamp;
    } else {
      this.steadySince = null;
    }
    const steady = this.steadySince !== null && a.timestamp - this.steadySince >= this.steadyMs;

    // Next target: nearest uncaptured in the earliest unfinished ring (so the user finishes a ring before tilting).
    let next: ScanTarget | null = null, nextD = Infinity, nextRing = Infinity;
    // Capture candidate: nearest uncaptured target of ANY ring within tolerance.
    let near: ScanTarget | null = null, nearD = Infinity;
    for (let i = 0; i < this.targets.length; i++) {
      const t = this.targets[i];
      if (t.captured) continue;
      const d = angleBetween(current.yaw, current.pitch, t.yaw, t.pitch);
      const ring = this.ringOf[i];
      if (ring < nextRing || (ring === nextRing && d < nextD)) { next = t; nextD = d; nextRing = ring; }
      if (d <= this.tolerance && d < nearD) { near = t; nearD = d; }
    }
    if (near) next = near;

    const coverage = this.coverage;
    let hint: ScanHint;
    let shouldCapture: ScanTarget | null = null;
    if (!next) {
      hint = 'done';
    } else if (near) {
      if (steady) { hint = 'capturing'; shouldCapture = near; } else hint = 'hold-steady';
    } else {
      const dy = wrapAngle(next.yaw - current.yaw) * Math.cos(next.pitch);
      const dp = next.pitch - current.pitch;
      hint = Math.abs(dp) > Math.abs(dy) ? (dp > 0 ? 'tilt-up' : 'tilt-down') : (dy > 0 ? 'turn-right' : 'turn-left');
    }
    return { current, next, shouldCapture, coverage, hint };
  }
}
