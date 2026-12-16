"""Prepares raw inputs for realimage.test.ts and renders its outputs to PNG.

  python3 prep_real.py prep  <fixtures_dir> <work_dir>     # jpg -> .bin (+ sloppy coarse masks)
  python3 prep_real.py render <work_dir>                    # .bin outputs -> PNGs (+ zoomed crops)
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# rough hand-made polygons (full-res coords) – deliberately not exact
OBJECTS = {
    'ottoman': dict(image='room1.jpg', poly=[(758, 688), (766, 681), (952, 681), (1038, 738), (1040, 778), (1035, 792),
                                             (1034, 850), (1020, 860), (990, 858), (985, 850), (830, 852), (825, 868),
                                             (790, 870), (776, 852), (764, 800), (755, 752), (755, 700)],
                    # rough "what should be here" labels for the inpaint guide: 0 = floor, 1 = everything else
                    floor=[(742, 1000), (742, 738), (965, 738), (965, 705), (1500, 722), (1500, 1000)]),
    'backpack': dict(image='room2.jpg', polys=[[(1012, 688), (1002, 700), (1000, 730), (986, 740), (984, 800), (992, 860),
                                                (1000, 885), (1030, 895), (1060, 898), (1085, 880), (1112, 870), (1118, 858),
                                                (1108, 845), (1102, 800), (1110, 785), (1099, 762), (1086, 740), (1074, 723), (1062, 708),
                                                (1040, 715), (1020, 705), (1018, 690)]]),
    # two separate thin-ish parts (A-frame desk legs) with background visible between them
    'legs': dict(image='room2.jpg', polys=[[(182, 562), (234, 562), (213, 840), (168, 840)],
                                           [(289, 580), (334, 576), (372, 936), (330, 946)]]),
}

def sloppy_mask(size, poly, low=256):
    """Rasterise at ~256px like a SAM low-res mask, then upsample -> edges off by a few px."""
    W, H = size
    s = low / max(W, H)
    lw, lh = int(round(W * s)), int(round(H * s))
    m = Image.new('L', (lw, lh), 0)
    for p in poly:
        ImageDraw.Draw(m).polygon([(x * s, y * s) for x, y in p], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(0.7))
    return m.resize((W, H), Image.BILINEAR)

def prep(fix, work):
    os.makedirs(work, exist_ok=True)
    meta = {}
    for name, o in OBJECTS.items():
        im = Image.open(os.path.join(fix, o['image'])).convert('RGBA')
        base = os.path.splitext(o['image'])[0]
        np.asarray(im).tofile(os.path.join(work, base + '.rgba.bin'))
        m = sloppy_mask(im.size, o.get('polys') or [o['poly']])
        np.asarray(m).tofile(os.path.join(work, name + '.mask.bin'))
        m.save(os.path.join(work, name + '.mask.png'))
        meta[name] = dict(image=base, width=im.size[0], height=im.size[1], guide='floor' in o)
        if 'floor' in o:
            g = Image.new('L', im.size, 1)
            ImageDraw.Draw(g).polygon(o['floor'], fill=0)
            np.asarray(g).tofile(os.path.join(work, name + '.guide.bin'))
    json.dump(meta, open(os.path.join(work, 'meta.json'), 'w'))

def zoom(im, box, k=4):
    c = im.crop(box)
    return c.resize((c.size[0] * k, c.size[1] * k), Image.NEAREST)

def render(work):
    outs = json.load(open(os.path.join(work, 'outputs.json')))
    for o in outs:
        arr = np.fromfile(os.path.join(work, o['file']), dtype=np.uint8)
        ch = o['channels']
        arr = arr.reshape(o['height'], o['width'], ch) if ch > 1 else arr.reshape(o['height'], o['width'])
        im = Image.fromarray(arr, {1: 'L', 3: 'RGB', 4: 'RGBA'}[ch])
        im.save(os.path.join(work, o['name'] + '.png'))
        if o.get('composite'):
            for bgname, bg in (('magenta', (255, 0, 255)), ('white', (255, 255, 255))):
                c = Image.new('RGBA', im.size, bg + (255,))
                c.alpha_composite(im)
                c.convert('RGB').save(os.path.join(work, o['name'] + '_' + bgname + '.png'))

if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        prep(sys.argv[2], sys.argv[3])
    else:
        render(sys.argv[2])
