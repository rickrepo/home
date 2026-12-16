import type { Vec3 } from '../core/types';

/**
 * Device attitude → gravity and camera rotation.
 *
 * DERIVATION (W3C DeviceOrientation spec)
 *   Device frame : x = right edge of the phone, y = top edge, z = out of the screen (natural portrait).
 *   Earth frame  : X = east, Y = north, Z = up.
 *   The spec's intrinsic Z-X'-Y'' angles give  R = Rz(alpha)·Rx(beta)·Ry(gamma),  v_earth = R·v_device.
 *
 *   Rear camera, as DISPLAYED (browser rotates frames to the current screen orientation θ = screen.orientation.angle;
 *   the screen frame is the device frame rotated by −θ about device z):
 *     camX (image right) = ( cosθ, −sinθ, 0)     camY (image down) = (−sinθ, −cosθ, 0)     camZ (optical axis) = (0, 0, −1)
 *   (θ = 0: right = +x, down = −y. θ = 90, phone turned counter-clockwise so its +x edge is up: right = −y, down = −x.)
 *
 *   World frame (core/types): +Y up, right-handed. We use  world x = east, y = up, z = −north.
 *   rotation (camera→world) = M·R·B  with B = [camX camY camZ] as columns and M = earth→world.
 *   upCam = rotationᵀ·(0,1,0) = second row of `rotation`.
 *
 * GIMBAL LOCK: at beta = ±90° (phone upright — the most common shooting pose!) alpha and gamma are
 * degenerate: only alpha±gamma is defined and browsers report jumpy individual values. The *matrix*
 * R is still well defined and continuous, so everything here goes Euler → matrix immediately and all
 * downstream quantities (upCam, yaw, pitch, angular speed) are computed from matrices. Never difference
 * Euler angles. (Similarly at gamma = ±90°, level landscape, beta/alpha flip by 180° — harmless in matrix form.)
 */

export interface Attitude {
  /** World-up in the (displayed) camera frame, unit. */
  upCam: Vec3;
  /** Camera-to-world rotation, row-major 3x3, world +Y up; yaw relative to an arbitrary but stable reference. */
  rotation: number[];
  /** Angular speed estimate rad/s (devicemotion rotationRate when fresh, else from successive attitudes). */
  angularSpeed: number;
  /** ms, performance.now() clock. */
  timestamp: number;
  /** Compass heading of the top of the device, degrees clockwise from north, when the platform offers one (iOS webkitCompassHeading / Android absolute). Noisy indoors; informational only. */
  heading?: number;
}

const DEG = Math.PI / 180;

/** Device→earth matrix (row-major) from W3C alpha/beta/gamma in degrees. */
export function deviceMatrixFromEuler(alpha: number, beta: number, gamma: number): number[] {
  const a = alpha * DEG, b = beta * DEG, g = gamma * DEG;
  const cA = Math.cos(a), sA = Math.sin(a), cB = Math.cos(b), sB = Math.sin(b), cG = Math.cos(g), sG = Math.sin(g);
  return [
    cA * cG - sA * sB * sG, -cB * sA, cG * sA * sB + cA * sG,
    cG * sA + cA * sB * sG, cA * cB, sA * sG - cA * cG * sB,
    -cB * sG, sB, cB * cG,
  ];
}

/** Device→reference matrix (row-major) from a unit quaternion [x,y,z,w] (Generic Sensor API OrientationSensor.quaternion). */
export function deviceMatrixFromQuaternion(q: ArrayLike<number>): number[] {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  const x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

/** Device→earth matrix R (row-major, earth Z up) + screen angle → camera attitude. */
export function attitudeFromDeviceMatrix(R: ArrayLike<number>, screenAngle: number): { upCam: Vec3; rotation: number[] } {
  const t = screenAngle * DEG;
  // Snap the usual 0/90/180/270 so results are exact.
  const c = Math.round(Math.cos(t) * 1e9) / 1e9, s = Math.round(Math.sin(t) * 1e9) / 1e9;
  // E = R·B, B columns: camX=(c,-s,0), camY=(-s,-c,0), camZ=(0,0,-1).
  const e = (r: number): Vec3 => [R[r * 3] * c - R[r * 3 + 1] * s, -R[r * 3] * s - R[r * 3 + 1] * c, -R[r * 3 + 2]];
  const east = e(0), north = e(1), up = e(2);
  const rotation = [
    east[0], east[1], east[2],
    up[0], up[1], up[2],
    -north[0], -north[1], -north[2],
  ];
  const n = Math.hypot(up[0], up[1], up[2]) || 1;
  return { upCam: [up[0] / n, up[1] / n, up[2] / n], rotation };
}

/**
 * Pure: alpha/beta/gamma (degrees, W3C deviceorientation Z-X'-Y'' convention) + screen angle (0/90/180/270,
 * screen.orientation.angle) → {upCam, rotation}. The rear camera looks along device −Z.
 */
export function attitudeFromEuler(alpha: number, beta: number, gamma: number, screenAngle: number): { upCam: Vec3; rotation: number[] } {
  return attitudeFromDeviceMatrix(deviceMatrixFromEuler(alpha, beta, gamma), screenAngle);
}

/** Same for a Generic-Sensor quaternion [x,y,z,w]. */
export function attitudeFromQuaternion(q: ArrayLike<number>, screenAngle: number): { upCam: Vec3; rotation: number[] } {
  return attitudeFromDeviceMatrix(deviceMatrixFromQuaternion(q), screenAngle);
}

/**
 * View direction of a camera→world rotation.
 * yaw: radians, 0 = world −Z ("north" of the sensor reference), POSITIVE = TURNING RIGHT (clockwise seen from above).
 * pitch: radians, > 0 looking up.  roll: radians, rotation of the image about the optical axis (0 = level; undefined-ish looking straight up/down).
 */
export function viewAngles(rotation: ArrayLike<number>): { yaw: number; pitch: number; roll: number } {
  const fx = rotation[2], fy = rotation[5], fz = rotation[8];       // camera +Z in world
  const pitch = Math.asin(Math.max(-1, Math.min(1, fy)));
  const yaw = Math.atan2(fx, -fz);
  // upCam = (rotation[3], rotation[4], rotation[5]); level ⇒ x component 0, y negative.
  const roll = Math.atan2(rotation[3], -rotation[4]);
  return { yaw, pitch, roll };
}

/** Rotation angle (radians) between two row-major rotation matrices. */
export function rotationAngleBetween(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let tr = 0;
  for (let i = 0; i < 9; i++) tr += a[i] * b[i];                  // trace(aᵀ b)
  return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
}

/** Current screen rotation in degrees (0/90/180/270), as used by attitudeFromEuler. */
export function getScreenAngle(): number {
  try {
    const so: any = (globalThis as any).screen?.orientation;
    let a: unknown = so?.angle;
    if (typeof a !== 'number') a = (globalThis as any).orientation;       // legacy window.orientation (−90/0/90/180)
    if (typeof a !== 'number' || !isFinite(a)) return 0;
    return ((Math.round(a / 90) * 90) % 360 + 360) % 360;
  } catch { return 0; }
}

export interface MotionSensorOptions {
  /**
   * Android Chrome only: use the Generic Sensor API RelativeOrientationSensor (quaternion, 60 Hz, no magnetometer)
   * instead of deviceorientation events. Falls back automatically. Default false (unverified on real hardware).
   */
  preferGenericSensor?: boolean;
  /** How long start() waits for the first reading before resolving false. Default 1500 ms. */
  firstEventTimeoutMs?: number;
}

export class MotionSensor {
  onUpdate?: (a: Attitude) => void;

  private _latest: Attitude | null = null;
  private running = false;
  private cleanup: Array<() => void> = [];
  private lastRelativeAt = -1e9;
  private gyroSpeed = 0;
  private gyroAt = -1e9;
  private smoothedSpeed = 0;
  private heading: number | undefined;
  private firstResolve: ((ok: boolean) => void) | null = null;
  /** True when the last start() was refused by the permission prompt (or was not called from a user gesture). */
  permissionDenied = false;

  constructor(private readonly opts: MotionSensorOptions = {}) {}

  /** True on iOS 13+: start() must then be called from a user gesture (tap) so the permission prompt can show. */
  static needsPermission(): boolean {
    const g: any = globalThis as any;
    return typeof g.DeviceOrientationEvent?.requestPermission === 'function'
      || typeof g.DeviceMotionEvent?.requestPermission === 'function';
  }

  get latest(): Attitude | null { return this._latest; }

  /** Must be called from a user gesture on iOS. Resolves false if denied/unavailable (no reading within the timeout). Never rejects. */
  async start(): Promise<boolean> {
    if (this.running) return this._latest !== null;
    const g: any = globalThis as any;
    if (typeof g.addEventListener !== 'function' || typeof g.DeviceOrientationEvent === 'undefined') return false;

    // Permission. iOS 13+ shows a system dialog and needs a user gesture; recent Chromium also exposes
    // requestPermission(). Both requests must be issued synchronously inside the gesture (one dialog).
    // A refusal/rejection is not treated as final by itself: we still listen, and report failure only if
    // no reading arrives (on iOS none will; elsewhere events may flow regardless).
    let denied = false;
    try {
      const reqs: Promise<string>[] = [];
      if (typeof g.DeviceOrientationEvent?.requestPermission === 'function') reqs.push(Promise.resolve(g.DeviceOrientationEvent.requestPermission()));
      if (typeof g.DeviceMotionEvent?.requestPermission === 'function') reqs.push(Promise.resolve(g.DeviceMotionEvent.requestPermission()));
      if (reqs.length) {
        const res = await Promise.all(reqs.map((p) => p.catch(() => 'denied')));
        denied = res[0] !== 'granted';
      }
    } catch { denied = true; }
    this.permissionDenied = denied;

    this.running = true;
    const on = (type: string, fn: (e: any) => void) => {
      g.addEventListener(type, fn, true);
      this.cleanup.push(() => g.removeEventListener(type, fn, true));
    };

    let genericActive = false;
    if (this.opts.preferGenericSensor && typeof g.RelativeOrientationSensor === 'function') {
      try {
        const sensor = new g.RelativeOrientationSensor({ frequency: 60, referenceFrame: 'device' });
        sensor.addEventListener('reading', () => {
          if (!sensor.quaternion) return;
          genericActive = true;
          this.push(deviceMatrixFromQuaternion(sensor.quaternion));
        });
        sensor.addEventListener('error', () => { genericActive = false; });
        sensor.start();
        this.cleanup.push(() => { try { sensor.stop(); } catch { /* ignore */ } });
      } catch { genericActive = false; }
    }

    on('deviceorientation', (e: DeviceOrientationEvent & { webkitCompassHeading?: number }) => {
      if (typeof e.webkitCompassHeading === 'number' && e.webkitCompassHeading >= 0) this.heading = e.webkitCompassHeading;
      if (e.alpha == null || e.beta == null || e.gamma == null) return;
      this.lastRelativeAt = performance.now();
      if (e.absolute) this.heading = (360 - e.alpha) % 360;
      if (genericActive) return;
      this.push(deviceMatrixFromEuler(e.alpha, e.beta, e.gamma));
    });
    // Android Chrome: 'deviceorientation' is the gyro+accel fusion (stable yaw, slow drift, immune to indoor magnetic
    // disturbance) — preferred for scanning. The absolute event supplies a compass heading and is the attitude
    // fallback when the relative event is silent.
    on('deviceorientationabsolute', (e: DeviceOrientationEvent) => {
      if (e.alpha == null || e.beta == null || e.gamma == null) return;
      this.heading = (360 - e.alpha) % 360;
      if (genericActive || performance.now() - this.lastRelativeAt < 500) return;
      this.push(deviceMatrixFromEuler(e.alpha, e.beta, e.gamma));
    });
    on('devicemotion', (e: DeviceMotionEvent) => {
      const r = e.rotationRate;
      if (!r || r.alpha == null || r.beta == null || r.gamma == null) return;
      this.gyroSpeed = Math.hypot(r.alpha, r.beta, r.gamma) * DEG;     // spec: deg/s
      this.gyroAt = performance.now();
    });

    if (this._latest) return true;
    return new Promise<boolean>((resolve) => {
      const wait = denied ? Math.min(400, this.opts.firstEventTimeoutMs ?? 400) : (this.opts.firstEventTimeoutMs ?? 1500);
      const t = setTimeout(() => { this.firstResolve = null; resolve(false); }, wait);
      this.firstResolve = (ok) => { clearTimeout(t); this.firstResolve = null; resolve(ok); };
    });
  }

  stop(): void {
    for (const c of this.cleanup) { try { c(); } catch { /* ignore */ } }
    this.cleanup = [];
    this.running = false;
    this.firstResolve?.(false);
  }

  private push(R: number[]): void {
    const now = performance.now();
    const { upCam, rotation } = attitudeFromDeviceMatrix(R, getScreenAngle());
    let speed: number;
    if (now - this.gyroAt < 250) {
      speed = this.gyroSpeed;
    } else if (this._latest && now > this._latest.timestamp) {
      const dt = (now - this._latest.timestamp) / 1000;
      // A screen-orientation change shows up as a 90° jump; ignore implausible rates.
      const inst = rotationAngleBetween(this._latest.rotation, rotation) / dt;
      const clamped = inst > 20 ? this.smoothedSpeed : inst;
      const k = Math.min(1, dt / 0.08);                               // ~80 ms low-pass (differences are noisy)
      speed = this.smoothedSpeed + (clamped - this.smoothedSpeed) * k;
    } else {
      speed = 0;
    }
    this.smoothedSpeed = speed;
    const att: Attitude = { upCam, rotation, angularSpeed: speed, timestamp: now };
    if (this.heading !== undefined) att.heading = this.heading;
    this._latest = att;
    this.firstResolve?.(true);
    try { this.onUpdate?.(att); } catch (err) { console.error('[capture] onUpdate handler threw', err); }
  }
}
