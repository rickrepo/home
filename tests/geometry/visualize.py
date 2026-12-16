"""Visualise run-real.mjs output: floor-mask overlay, bird's-eye and side views of the point cloud.
   python3 tests/geometry/visualize.py OUT_DIR [names]"""
import sys, json, os
import numpy as np
from PIL import Image, ImageDraw

out = sys.argv[1]
names = sys.argv[2].split(',') if len(sys.argv) > 2 else ['room1', 'room2', 'office', 'lounge']
here = os.path.dirname(os.path.abspath(__file__))

def scatter(ax0, ax1, col, lim0, lim1, size=520, title=''):
    """Density-accumulated coloured scatter. ax0 -> x (right), ax1 -> y (up)."""
    W = size; H = int(size * (lim1[1] - lim1[0]) / (lim0[1] - lim0[0]))
    acc = np.zeros((H, W, 3), np.float64); cnt = np.zeros((H, W), np.float64)
    px = ((ax0 - lim0[0]) / (lim0[1] - lim0[0]) * (W - 1)).astype(int)
    py = ((lim1[1] - ax1) / (lim1[1] - lim1[0]) * (H - 1)).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    np.add.at(acc, (py[ok], px[ok]), col[ok]); np.add.at(cnt, (py[ok], px[ok]), 1)
    img = np.full((H, W, 3), 255, np.uint8)
    m = cnt > 0
    c = acc[m] / cnt[m][:, None]
    dens = np.clip(cnt[m] / 6.0, 0.25, 1)[:, None]
    img[m] = (255 - (255 - c) * dens).astype(np.uint8)
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    # 1 m grid
    for g in np.arange(np.ceil(lim0[0]), lim0[1] + 1e-6, 1.0):
        x = int((g - lim0[0]) / (lim0[1] - lim0[0]) * (W - 1)); d.line([(x, 0), (x, H)], fill=(205, 205, 225) if g else (120, 120, 200))
    for g in np.arange(np.ceil(lim1[0]), lim1[1] + 1e-6, 1.0):
        y = int((lim1[1] - g) / (lim1[1] - lim1[0]) * (H - 1)); d.line([(0, y), (W, y)], fill=(205, 205, 225) if g else (120, 120, 200))
    im2 = Image.fromarray(np.minimum(np.asarray(im), img)); d = ImageDraw.Draw(im2)
    d.text((6, 4), title, fill=(0, 0, 0))
    return im2

for name in names:
    c = json.load(open(f'{out}/{name}.calib.json'))
    w, h = c['width'], c['height']
    z = np.fromfile(f'{out}/{name}.metric.bin', dtype=np.float32).reshape(h, w)
    fm = np.fromfile(f'{out}/{name}.floor.bin', dtype=np.uint8).reshape(h, w)
    photo = Image.open(f'{here}/../fixtures/{name}.jpg').convert('RGB').resize((w, h))
    rgb = np.asarray(photo).astype(np.float64)
    # overlay
    ov = rgb.copy(); m = fm > 0
    ov[m] = ov[m] * 0.45 + np.array([0, 220, 90]) * 0.55
    ov = Image.fromarray(ov.astype(np.uint8)); d = ImageDraw.Draw(ov)
    k = c['k']; up = c['upCam']
    # horizon line: up . r = 0
    pts = []
    for u in (0, w):
        x = (u - k['cx']) / k['fx']
        if abs(up[1]) > 1e-6:
            yv = -(up[0] * x + up[2]) / up[1]; pts.append((u, yv * k['fy'] + k['cy']))
    if len(pts) == 2: d.line(pts, fill=(255, 40, 40), width=2)
    d.text((6, 4), f"{name} pitch {np.degrees(c['pitch']):.1f} roll {np.degrees(c['roll']):.1f} conf {c['floorConfidence']:.2f} floor {c['floorFraction']*100:.0f}%", fill=(255, 255, 0))
    # cloud
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    X = (uu - k['cx']) / k['fx'] * z; Y = (vv - k['cy']) / k['fy'] * z
    P = np.stack([X, Y, z], -1).reshape(-1, 3)
    R = np.array(c['R']).reshape(3, 3)
    Pw = P @ R.T; Pw[:, 1] += c['cameraHeight']
    col = rgb.reshape(-1, 3)
    # drop flying pixels (depth discontinuities)
    gz = np.maximum(np.abs(np.gradient(z, axis=0)), np.abs(np.gradient(z, axis=1))) / z
    keep = (gz.reshape(-1) < 0.03) & (z.reshape(-1) < 14)
    Pw = Pw[keep]; col = col[keep]
    far = np.percentile(-Pw[:, 2], 99) * 1.1 + 0.3
    half = max(np.percentile(np.abs(Pw[:, 0]), 99) * 1.1, 1.5)
    top = scatter(Pw[:, 0], -Pw[:, 2], col, (-half, half), (-0.3, far), title='TOP (x right, forward up), 1 m grid')
    side = scatter(-Pw[:, 2], Pw[:, 1], col, (-0.3, far), (-0.5, 3.5), title='SIDE (forward right, y up)')
    front = scatter(Pw[:, 0], Pw[:, 1], col, (-half, half), (-0.5, 3.5), title='FRONT (x right, y up)')
    Wt = ov.width + top.width + 10
    Ht = max(ov.height + side.height + front.height + 20, top.height)
    sheet = Image.new('RGB', (Wt, Ht), (255, 255, 255))
    sheet.paste(ov, (0, 0)); sheet.paste(side, (0, ov.height + 10)); sheet.paste(front, (0, ov.height + side.height + 20)); sheet.paste(top, (ov.width + 10, 0))
    sheet.save(f'{out}/{name}_views.png')
    print('wrote', f'{out}/{name}_views.png', sheet.size)
