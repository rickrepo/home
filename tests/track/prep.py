"""Prepare evaluation inputs for tests/track/eval.mjs: grayscale 480x360 tracking frames (one u8 blob).
usage: python3 -I prep.py <fr1_room dir> <out dir>"""
import json, sys, os
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(src, 'prepared/frames.json')))
W, H = 480, 360
buf = np.zeros((len(meta['frames']), H, W), np.uint8)
for i, f in enumerate(meta['frames']):
    im = Image.open(os.path.join(src, f['rgb'])).convert('L').resize((W, H), Image.BILINEAR)
    buf[i] = np.asarray(im)
buf.tofile(os.path.join(out, 'gray_480x360.u8'))
print('wrote', buf.shape)
