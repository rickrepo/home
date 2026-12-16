// Scratch script: run Depth Anything V2 (small) on the fixture photos and save the raw
// predicted_depth (affine-invariant inverse depth) as Float32 .bin + dims JSON.
//   NODE_USE_ENV_PROXY=1 node tests/geometry/dump-depth.mjs
import { AutoModelForDepthEstimation, AutoImageProcessor, RawImage } from '@huggingface/transformers';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, '..', 'fixtures');
let out = join(here, 'data');
// optional: --dir IN_OUT_DIR  -> process every .jpg in that directory, writing .bin/.json next to it
const dirArg = process.argv.indexOf('--dir');
const { readdirSync } = await import('node:fs');
const customDir = dirArg >= 0 ? process.argv[dirArg + 1] : null;
const names = customDir
  ? readdirSync(customDir).filter((f) => f.endsWith('.jpg')).map((f) => f.slice(0, -4))
  : process.argv.slice(2).length ? process.argv.slice(2) : ['room1', 'room2', 'office', 'lounge'];

if (customDir) out = customDir;
const MODEL = 'onnx-community/depth-anything-v2-small';
// Use model + processor directly (the 'depth-estimation' pipeline upsamples to the photo size;
// we want the network's native ~518 px output, which is what the app feeds to the geometry module).
const model = await AutoModelForDepthEstimation.from_pretrained(MODEL, { dtype: 'fp32' });
const processor = await AutoImageProcessor.from_pretrained(MODEL);
const depth = async (img) => model(await processor(img));
for (const name of names) {
  const img = await RawImage.read(join(customDir ?? fixtures, name + '.jpg'));
  const t0 = performance.now();
  const res = await depth(img);
  const t = res.predicted_depth;
  const dims = t.dims.slice(-2); // [h, w]
  const data = t.data instanceof Float32Array ? t.data : Float32Array.from(t.data);
  writeFileSync(join(out, name + '.bin'), Buffer.from(data.buffer, data.byteOffset, data.byteLength));
  let mn = Infinity, mx = -Infinity;
  for (const v of data) { if (v < mn) mn = v; if (v > mx) mx = v; }
  writeFileSync(join(out, name + '.json'), JSON.stringify({ width: dims[1], height: dims[0], imageWidth: img.width, imageHeight: img.height, min: mn, max: mx, kind: 'relative-disparity', model: 'onnx-community/depth-anything-v2-small' }));
  console.log(name, t.dims, 'min', mn, 'max', mx, (performance.now() - t0).toFixed(0) + 'ms');
}
