"""Build a small 'virtual rotational scan' from ONE real photo: perspective re-renders of
room1.jpg for a camera rotated about its centre (exact homographies for the assumed focal
length). Each view is then run through the depth network separately (dump-depth.mjs), so every
view has its own unknown (a, b) — a real-data test of fuseRoomScan's overlap propagation.
   python3 tests/geometry/make-virtual-scan.py OUT_DIR [focal35]"""
import sys, os, json
import numpy as np
from PIL import Image

out = sys.argv[1]; focal35 = float(sys.argv[2]) if len(sys.argv) > 2 else 26.0
here = os.path.dirname(os.path.abspath(__file__))
src = np.asarray(Image.open(f'{here}/../fixtures/room1.jpg').convert('RGB')).astype(np.float32)
H, W = src.shape[:2]
f = np.hypot(W, H) * focal35 / 43.2666
VW, VH = 640, 480
os.makedirs(out, exist_ok=True)
views = []
for pitch in (11.0, -11.0):          # + = looking down
    for yaw in (-14.0, 0.0, 14.0):   # + = to the right
        t, p = np.radians(pitch), np.radians(yaw)
        Rx = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        R = Ry @ Rx                  # view camera -> photo camera
        u, v = np.meshgrid(np.arange(VW) + 0.5, np.arange(VH) + 0.5)
        rays = np.stack([(u - VW / 2) / f, (v - VH / 2) / f, np.ones_like(u)], -1) @ R.T
        x = rays[..., 0] / rays[..., 2] * f + W / 2 - 0.5
        y = rays[..., 1] / rays[..., 2] * f + H / 2 - 0.5
        assert x.min() >= 0 and y.min() >= 0 and x.max() <= W - 1 and y.max() <= H - 1, (pitch, yaw, x.min(), x.max(), y.min(), y.max())
        x0 = np.clip(np.floor(x).astype(int), 0, W - 2); y0 = np.clip(np.floor(y).astype(int), 0, H - 2)
        fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
        img = (src[y0, x0] * (1 - fx) + src[y0, x0 + 1] * fx) * (1 - fy) + (src[y0 + 1, x0] * (1 - fx) + src[y0 + 1, x0 + 1] * fx) * fy
        name = f'view_p{int(pitch)}_y{int(yaw)}'.replace('-', 'm')
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(f'{out}/{name}.jpg', quality=92)
        views.append({'name': name, 'pitch': pitch, 'yaw': yaw, 'R': R.reshape(-1).tolist(), 'width': VW, 'height': VH, 'f': f})
json.dump({'focal35': focal35, 'srcWidth': W, 'srcHeight': H, 'views': views}, open(f'{out}/views.json', 'w'))
print('wrote', len(views), 'views to', out)
