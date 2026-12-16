// Real-network test of fuseRoomScan's cross-frame propagation (see make-virtual-scan.py).
//   python3 tests/geometry/make-virtual-scan.py $OUT/vscan 20
//   NODE_USE_ENV_PROXY=1 node tests/geometry/dump-depth.mjs --dir $OUT/vscan
//   node tests/geometry/run-virtual-scan.mjs $OUT
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
const here = dirname(fileURLToPath(import.meta.url));
const out = process.argv[2];
const geo = await import(pathToFileURL(join(out, 'build', 'geometry.mjs')).href);
const dir = join(out, 'vscan');
const meta = JSON.parse(readFileSync(join(dir, 'views.json'), 'utf8'));

const loadRaw = (jsonPath, binPath) => {
  const m = JSON.parse(readFileSync(jsonPath, 'utf8'));
  const buf = readFileSync(binPath);
  return { width: m.width, height: m.height, kind: 'relative-disparity', data: new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4).slice() };
};
// reference: the single-photo solve of the full photo, scaled by the left door (2.03 m)
const raw0 = loadRaw(join(here, 'data', 'room1.json'), join(here, 'data', 'room1.bin'));
const k0 = geo.defaultIntrinsics(meta.srcWidth, meta.srcHeight, meta.focal35);
const cal0 = geo.solveCalibration(raw0, k0, { references: [{ p0: [1050, 312], p1: [1050, 708], length: 2.03 }] });
const z0 = geo.toMetricDepth(raw0, cal0);
const R0 = geo.worldFromCamRotation(cal0.upCam);
console.log(`photo solve: pitch ${(cal0.pitch * 57.2958).toFixed(1)}° h ${cal0.cameraHeight.toFixed(3)} m`);

const frames = meta.views.map((v) => {
  const raw = loadRaw(join(dir, v.name + '.json'), join(dir, v.name + '.bin'));
  const img = readFileSync(join(dir, v.name + '.rgba'));
  return {
    id: v.name, raw,
    intrinsics: { width: v.width, height: v.height, fx: v.f, fy: v.f, cx: v.width / 2, cy: v.height / 2 },
    rotation: geo.mulMat3(R0, v.R),
    color: { width: 160, height: 120, data: new Uint8ClampedArray(img.buffer, img.byteOffset, img.byteLength) },
  };
});
let res;
const t0 = performance.now();
res = geo.fuseRoomScan(frames, { cameraHeight: cal0.cameraHeight });
console.log(`fuseRoomScan: ${(performance.now() - t0).toFixed(0)} ms, ${res.points.length / 3} points, ceiling ${res.ceilingHeight.toFixed(3)} m (detected ${res.ceilingDetected}), overlap rms ${(res.overlapRms * 100).toFixed(2)} %, dropped ${JSON.stringify(res.droppedFrameIds)}`);
for (const [i, v] of meta.views.entries()) {
  const c = res.calibrations[v.name];
  if (!c) { console.log(v.name, 'NOT CALIBRATED'); continue; }
  const f = frames[i];
  // compare against the single-photo metric depth, transformed into this view
  const errs = [], signed = [];
  for (let y = 20; y < v.height; y += 16)
    for (let x = 20; x < v.width; x += 16) {
      const r = [(x - v.width / 2) / v.f, (y - v.height / 2) / v.f, 1];
      const rs = geo.mulMat3Vec(v.R, r);
      const us = (rs[0] / rs[2]) * k0.fx + k0.cx, vs = (rs[1] / rs[2]) * k0.fy + k0.cy;
      const zs = geo.sampleDepth(z0, us, vs, k0.width, k0.height) / rs[2];
      const zv = geo.rawToMetric(geo.sampleBilinear(f.raw, x, y, v.width, v.height), c);
      errs.push(Math.abs(zv - zs) / zs); signed.push((zv - zs) / zs);
    }
  errs.sort((a, b) => a - b); signed.sort((a, b) => a - b);
  console.log(`${v.name.padEnd(16)} floorConf ${c.floorConfidence.toFixed(2)}  a ${c.a.toFixed(4)} b ${c.b.toFixed(4)}  vs photo depth: median |diff| ${(errs[errs.length >> 1] * 100).toFixed(1)} %  p90 ${(errs[Math.floor(errs.length * 0.9)] * 100).toFixed(1)} %  bias ${(signed[signed.length >> 1] * 100).toFixed(1)} %`);
}
writeFileSync(join(out, 'vscan.points.bin'), Buffer.from(res.points.buffer));
writeFileSync(join(out, 'vscan.colors.bin'), Buffer.from(res.colors.buffer));
writeFileSync(join(out, 'vscan.json'), JSON.stringify({ floorPolygon: res.floorPolygon, wallAngle: res.wallAngle, dimensions: res.dimensions, ceilingHeight: res.ceilingHeight }));
