"""Top-down + side view of a fused scan written by run-virtual-scan.mjs.  python3 visualize-scan.py OUT_DIR"""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
out = sys.argv[1]
P = np.fromfile(f'{out}/vscan.points.bin', dtype=np.float32).reshape(-1, 3)
C = np.fromfile(f'{out}/vscan.colors.bin', dtype=np.uint8).reshape(-1, 3)
meta = json.load(open(f'{out}/vscan.json'))
S = 110  # px per metre
def view(a, b, la, lb, title, poly=None):
    W = int((la[1] - la[0]) * S); H = int((lb[1] - lb[0]) * S)
    img = np.full((H, W, 3), 255, np.uint8)
    x = ((a - la[0]) * S).astype(int); y = ((lb[1] - b) * S).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    img[y[ok], x[ok]] = C[ok]
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for g in range(int(np.ceil(la[0])), int(la[1]) + 1): d.line([((g - la[0]) * S, 0), ((g - la[0]) * S, H)], fill=(190, 190, 230))
    for g in range(int(np.ceil(lb[0])), int(lb[1]) + 1): d.line([(0, (lb[1] - g) * S), (W, (lb[1] - g) * S)], fill=(190, 190, 230))
    if poly: d.line([((px - la[0]) * S, (lb[1] - pz) * S) for px, pz in poly + poly[:1]], fill=(255, 0, 0), width=2)
    d.text((5, 3), title, fill=(0, 0, 0))
    return im
top = view(P[:, 0], -P[:, 2], (-3.5, 3.5), (-0.5, 6), 'TOP (x right, forward up); red = floorPolygon', [(x, -z) for x, z in meta['floorPolygon']])
side = view(-P[:, 2], P[:, 1], (-0.5, 6), (-0.3, 3), f"SIDE (forward right, y up) ceiling {meta['ceilingHeight']:.2f} m")
sheet = Image.new('RGB', (top.width + side.width + 10, max(top.height, side.height)), (255, 255, 255))
sheet.paste(top, (0, 0)); sheet.paste(side, (top.width + 10, 0)); sheet.save(f'{out}/vscan_views.png'); print(sheet.size)
