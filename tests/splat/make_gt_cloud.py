#!/usr/bin/env python3
"""Build a crude ground-truth surfel cloud from the TUM fr1_room RGB-D keyframes (test data for src/splat).

  python3 tests/splat/make_gt_cloud.py <fr1_room dir> <out.surfels.bin> [voxel_m=0.01]

Unprojects every KEYFRAME's GT depth with its GT pose, estimates normals from depth gradients, voxel-deduplicates
(keeping the sample seen from closest), shifts the floor to y = 0 and writes

  header (16 bytes, little endian): magic 'SRFL' | u32 version=1 | u32 count | u32 reserved
  f32 positions[3n] | f32 radii[n] | i8 normals[3n] | u8 colors[3n]

plus <out>.json  { count, yShift, voxel, bounds } (yShift must be ADDED to gtT[1] of the dataset poses).
"""
import json, sys, os
import numpy as np
from PIL import Image

root = sys.argv[1]
out = sys.argv[2]
voxel = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
meta = json.load(open(os.path.join(root, 'prepared', 'frames.json')))
K = meta['intrinsics']
fx, fy, cx, cy = K['fx'], K['fy'], K['cx'], K['cy']
W, H = K['width'], K['height']
uu, vv = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
xr = (uu - cx) / fx
yr = (vv - cy) / fy

def smooth_depth(z):
    """5x5 bilateral-ish box filter: average of valid neighbours within 2.5% of the centre depth."""
    acc = np.zeros_like(z); cnt = np.zeros_like(z)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            s = np.roll(np.roll(z, dy, 0), dx, 1)
            ok = (s > 0) & (np.abs(s - z) < 0.025 * z)
            acc += np.where(ok, s, 0); cnt += ok
    return np.where((z > 0) & (cnt >= 8), acc / np.maximum(cnt, 1), 0)

def reduce(P, N, C, Z):
    key = np.floor(P / voxel).astype(np.int64)
    key = (key[:, 0] + 4096) | ((key[:, 1] + 4096) << 16) | ((key[:, 2] + 4096) << 32)
    order = np.lexsort((Z, key))
    ks = key[order]
    first = np.ones(len(ks), bool); first[1:] = ks[1:] != ks[:-1]
    sel = order[first]
    return P[sel], N[sel], C[sel], Z[sel]

P = np.zeros((0, 3), np.float32); N = np.zeros((0, 3), np.float32); C = np.zeros((0, 3), np.uint8); Z = np.zeros(0, np.float32)
bp, bn, bc, bz = [], [], [], []
kfs = [f for f in meta['frames'] if f['keyframe'] is not None]
for i, f in enumerate(kfs):
    z = np.asarray(Image.open(os.path.join(root, f['depthGT'])), dtype=np.float32) / 5000.0
    rgb = np.asarray(Image.open(os.path.join(root, f['rgb'])).convert('RGB'))
    z = np.where(z > 3.8, 0, z)
    z = smooth_depth(z)
    X = xr * z; Y = yr * z
    pc = np.stack([X, Y, z], -1)
    s = 2
    du = np.zeros_like(pc); dv = np.zeros_like(pc)
    du[:, s:-s] = pc[:, 2 * s:] - pc[:, :-2 * s]
    dv[s:-s, :] = pc[2 * s:, :] - pc[:-2 * s, :]
    ok = z > 0
    okn = ok.copy()
    okn[:, s:-s] &= ok[:, 2 * s:] & ok[:, :-2 * s]
    okn[s:-s, :] &= ok[2 * s:, :] & ok[:-2 * s, :]
    okn[:, :s] = False; okn[:, -s:] = False; okn[:s, :] = False; okn[-s:, :] = False
    n = np.cross(du, dv)
    ln = np.linalg.norm(n, axis=-1)
    n /= np.maximum(ln, 1e-12)[..., None]
    ray = pc / np.maximum(np.linalg.norm(pc, axis=-1), 1e-9)[..., None]
    cos = -(n * ray).sum(-1)
    flip = cos < 0
    n[flip] *= -1; cos = np.abs(cos)
    okn &= (ln > 0) & (cos > 0.2)
    R = np.array(f['gtR'], np.float32).reshape(3, 3); t = np.array(f['gtT'], np.float32)
    m = okn
    bp.append(pc[m] @ R.T + t); bn.append(n[m] @ R.T); bc.append(rgb[m]); bz.append(z[m])
    if len(bp) == 8 or i == len(kfs) - 1:
        P, N, C, Z = reduce(np.concatenate([P] + bp), np.concatenate([N] + bn), np.concatenate([C] + bc), np.concatenate([Z] + bz))
        bp, bn, bc, bz = [], [], [], []
        print(f'{i + 1}/{len(kfs)} keyframes  {len(P)} surfels', flush=True)

# floor: lowest strong peak of the height histogram among up-facing surfels
up = N[:, 1] > 0.9
ys = P[up, 1]
hist, edges = np.histogram(ys, bins=np.arange(ys.min(), ys.max() + 0.02, 0.02))
thr = 0.3 * hist.max()
k = int(np.argmax(hist > thr))
k = k + int(np.argmax(hist[k:k + 8]))
sel = ys[(ys > edges[k] - 0.03) & (ys < edges[k + 1] + 0.03)]
floor_y = float(np.median(sel))
P[:, 1] -= floor_y
count = len(P)
radii = np.full(count, voxel * 1.41421 * 0.85, np.float32)
with open(out, 'wb') as fh:
    fh.write(b'SRFL'); fh.write(np.array([1, count, 0], np.uint32).tobytes())
    fh.write(P.astype('<f4').tobytes()); fh.write(radii.tobytes())
    fh.write(np.clip(np.round(N * 127), -127, 127).astype(np.int8).tobytes()); fh.write(C.tobytes())
json.dump({'count': count, 'yShift': -floor_y, 'voxel': voxel,
           'bounds': {'min': np.percentile(P, 0.5, 0).tolist(), 'max': np.percentile(P, 99.5, 0).tolist()}}, open(out + '.json', 'w'))
print('wrote', out, count, 'surfels; floor was at y =', floor_y)
