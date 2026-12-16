/**
 * Small dense linear-algebra helpers for the tracking module (no dependencies, typed arrays).
 * Rotations are row-major 3x3 number[] (camera-to-world unless stated).
 */
export type Mat3 = number[];

export function mul3(a: ArrayLike<number>, b: ArrayLike<number>): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7], a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7], a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}
export function tr3(m: ArrayLike<number>): Mat3 {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}
/** aᵀ·b */
export function mulT3(a: ArrayLike<number>, b: ArrayLike<number>): Mat3 {
  return mul3(tr3(a), b);
}

/** Rodrigues: rotation matrix of the rotation vector w (radians). */
export function expSO3(wx: number, wy: number, wz: number): Mat3 {
  const th2 = wx * wx + wy * wy + wz * wz;
  let A: number;
  let B: number;
  if (th2 < 1e-12) {
    A = 1 - th2 / 6;
    B = 0.5 - th2 / 24;
  } else {
    const th = Math.sqrt(th2);
    A = Math.sin(th) / th;
    B = (1 - Math.cos(th)) / th2;
  }
  return [
    1 - B * (wy * wy + wz * wz), B * wx * wy - A * wz, B * wx * wz + A * wy,
    B * wx * wy + A * wz, 1 - B * (wx * wx + wz * wz), B * wy * wz - A * wx,
    B * wx * wz - A * wy, B * wy * wz + A * wx, 1 - B * (wx * wx + wy * wy),
  ];
}

/** Rotation vector of a rotation matrix. */
export function logSO3(R: ArrayLike<number>): [number, number, number] {
  const c = Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) / 2));
  const th = Math.acos(c);
  const vx = R[7] - R[5];
  const vy = R[2] - R[6];
  const vz = R[3] - R[1];
  if (th < 1e-6) return [vx / 2, vy / 2, vz / 2];
  if (Math.PI - th < 1e-4) {
    // near 180°: axis from the diagonal
    const xx = Math.sqrt(Math.max(0, (R[0] + 1) / 2));
    const yy = Math.sqrt(Math.max(0, (R[4] + 1) / 2));
    const zz = Math.sqrt(Math.max(0, (R[8] + 1) / 2));
    let ax = xx;
    let ay = yy;
    let az = zz;
    if (xx >= yy && xx >= zz) {
      ay = R[1] + R[3] < 0 ? -yy : yy;
      az = R[2] + R[6] < 0 ? -zz : zz;
    } else if (yy >= zz) {
      ax = R[1] + R[3] < 0 ? -xx : xx;
      az = R[5] + R[7] < 0 ? -zz : zz;
    } else {
      ax = R[2] + R[6] < 0 ? -xx : xx;
      ay = R[5] + R[7] < 0 ? -yy : yy;
    }
    const n = Math.hypot(ax, ay, az) || 1;
    return [(ax / n) * th, (ay / n) * th, (az / n) * th];
  }
  const k = th / (2 * Math.sin(th));
  return [vx * k, vy * k, vz * k];
}

/** Angle (radians) of the relative rotation between two rotation matrices. */
export function rotAngle(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const m = mulT3(a, b);
  return Math.acos(Math.max(-1, Math.min(1, (m[0] + m[4] + m[8] - 1) / 2)));
}

/** Re-orthonormalise a nearly-orthogonal matrix (Gram–Schmidt on rows). */
export function orthonormalize(R: ArrayLike<number>): Mat3 {
  let x = [R[0], R[1], R[2]];
  let y = [R[3], R[4], R[5]];
  let n = Math.hypot(x[0], x[1], x[2]) || 1;
  x = [x[0] / n, x[1] / n, x[2] / n];
  const d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  y = [y[0] - d * x[0], y[1] - d * x[1], y[2] - d * x[2]];
  n = Math.hypot(y[0], y[1], y[2]) || 1;
  y = [y[0] / n, y[1] / n, y[2] / n];
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  return [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]];
}

/** Inverse of a symmetric 3x3 given as [a00,a01,a02,a11,a12,a22]; returns null when singular. */
export function invSym3(a00: number, a01: number, a02: number, a11: number, a12: number, a22: number, out: Float64Array): boolean {
  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!(Math.abs(det) > 1e-300)) return false;
  const id = 1 / det;
  out[0] = c00 * id;
  out[1] = c01 * id;
  out[2] = c02 * id;
  out[3] = (a00 * a22 - a02 * a02) * id;
  out[4] = (a01 * a02 - a00 * a12) * id;
  out[5] = (a00 * a11 - a01 * a01) * id;
  return true;
}

/**
 * Solve A x = b for symmetric positive-definite A (n×n row-major, only the lower triangle is read;
 * A is overwritten by its Cholesky factor, b by the solution). Returns false if A is not PD.
 */
export function cholSolve(A: Float64Array, b: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    let d = A[rj + j];
    for (let k = 0; k < j; k++) d -= A[rj + k] * A[rj + k];
    if (!(d > 1e-300)) return false;
    d = Math.sqrt(d);
    A[rj + j] = d;
    const inv = 1 / d;
    for (let i = j + 1; i < n; i++) {
      const ri = i * n;
      let s = A[ri + j];
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      A[ri + j] = s * inv;
    }
  }
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[ri + k] * b[k];
    b[i] = s / A[ri + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
    b[i] = s / A[i * n + i];
  }
  return true;
}

/** Solve a small general n×n system in place by Gaussian elimination with partial pivoting. */
export function gaussSolve(A: number[] | Float64Array, b: number[] | Float64Array, n: number): boolean {
  for (let c = 0; c < n; c++) {
    let p = c;
    let best = Math.abs(A[c * n + c]);
    for (let r = c + 1; r < n; r++) {
      const v = Math.abs(A[r * n + c]);
      if (v > best) {
        best = v;
        p = r;
      }
    }
    if (!(best > 1e-14)) return false;
    if (p !== c) {
      for (let k = 0; k < n; k++) {
        const t = A[c * n + k];
        A[c * n + k] = A[p * n + k];
        A[p * n + k] = t;
      }
      const t = b[c];
      b[c] = b[p];
      b[p] = t;
    }
    const inv = 1 / A[c * n + c];
    for (let r = c + 1; r < n; r++) {
      const f = A[r * n + c] * inv;
      if (f === 0) continue;
      for (let k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= A[r * n + k] * b[k];
    b[r] = s / A[r * n + r];
  }
  return true;
}

/** Deterministic PRNG (mulberry32). */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Median of a numeric array (copies). NaN for empty input. */
export function median(v: ArrayLike<number>): number {
  const n = v.length;
  if (!n) return NaN;
  const a = Float64Array.from(v as ArrayLike<number>).sort();
  return n & 1 ? a[n >> 1] : 0.5 * (a[(n >> 1) - 1] + a[n >> 1]);
}

/**
 * Best rigid transform (R, t) with  q ≈ R·p + t  for 3-D point pairs (Horn's quaternion method,
 * closed form via power iteration on the 4x4 profile matrix). p, q: interleaved xyz; idx selects pairs.
 */
export function rigidFromPairs(p: ArrayLike<number>, q: ArrayLike<number>, idx: ArrayLike<number>): { R: Mat3; t: [number, number, number] } | null {
  const n = idx.length;
  if (n < 3) return null;
  let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 3;
    px += p[i]; py += p[i + 1]; pz += p[i + 2];
    qx += q[i]; qy += q[i + 1]; qz += q[i + 2];
  }
  px /= n; py /= n; pz /= n; qx /= n; qy /= n; qz /= n;
  let Sxx = 0, Sxy = 0, Sxz = 0, Syx = 0, Syy = 0, Syz = 0, Szx = 0, Szy = 0, Szz = 0;
  for (let k = 0; k < n; k++) {
    const i = idx[k] * 3;
    const ax = p[i] - px, ay = p[i + 1] - py, az = p[i + 2] - pz;
    const bx = q[i] - qx, by = q[i + 1] - qy, bz = q[i + 2] - qz;
    Sxx += ax * bx; Sxy += ax * by; Sxz += ax * bz;
    Syx += ay * bx; Syy += ay * by; Syz += ay * bz;
    Szx += az * bx; Szy += az * by; Szz += az * bz;
  }
  // Horn's symmetric 4x4 matrix N; its top eigenvector is the quaternion (w,x,y,z).
  const N = [
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ];
  // shift to make it positive definite, then power-iterate
  let shift = 0;
  for (let i = 0; i < 4; i++) {
    let s = 0;
    for (let j = 0; j < 4; j++) s += Math.abs(N[i * 4 + j]);
    if (s > shift) shift = s;
  }
  if (!(shift > 0)) return null;
  for (let i = 0; i < 4; i++) N[i * 4 + i] += shift;
  let v = [1, 0.1, 0.1, 0.1];
  for (let it = 0; it < 200; it++) {
    const w = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) w[i] = N[i * 4] * v[0] + N[i * 4 + 1] * v[1] + N[i * 4 + 2] * v[2] + N[i * 4 + 3] * v[3];
    const nn = Math.hypot(w[0], w[1], w[2], w[3]) || 1;
    let diff = 0;
    for (let i = 0; i < 4; i++) {
      w[i] /= nn;
      diff += Math.abs(w[i] - v[i]);
    }
    v = w;
    if (diff < 1e-13) break;
  }
  const [w, x, y, z] = v;
  const R = [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
  const t: [number, number, number] = [
    qx - (R[0] * px + R[1] * py + R[2] * pz),
    qy - (R[3] * px + R[4] * py + R[5] * pz),
    qz - (R[6] * px + R[7] * py + R[8] * pz),
  ];
  return { R, t };
}
