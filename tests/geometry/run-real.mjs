// Scratch validation on real Depth Anything V2 output (see dump-depth.mjs).
//   npx rolldown src/geometry/index.ts -o $OUT/build/geometry.mjs -f esm
//   node tests/geometry/run-real.mjs $OUT            (then: python3 tests/geometry/visualize.py $OUT)
// Solves each fixture with NO upCam (imported-photo path) and default intrinsics, writes
// metric depth / floor mask / calibration for the python visualiser, prints diagnostics.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const out = process.argv[2] || '/tmp/geometry-out';
mkdirSync(out, { recursive: true });
const geo = await import(pathToFileURL(join(out, 'build', 'geometry.mjs')).href);
const DEG = 180 / Math.PI;

// focal35 guesses per fixture (unknown cameras; room1 is a wide real-estate shot)
const FOCAL = { room1: Number(process.env.F_ROOM1 || 26), room2: 26, office: 26, lounge: 26 };
const names = (process.argv[3] ? process.argv[3].split(',') : ['room1', 'room2', 'office', 'lounge']);

export function load(name) {
  const meta = JSON.parse(readFileSync(join(here, 'data', name + '.json'), 'utf8'));
  const buf = readFileSync(join(here, 'data', name + '.bin'));
  const data = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4).slice();
  return { meta, raw: { width: meta.width, height: meta.height, data, kind: 'relative-disparity' } };
}

for (const name of names) {
  const { meta, raw } = load(name);
  const k = geo.defaultIntrinsics(meta.imageWidth, meta.imageHeight, FOCAL[name]);
  let cal;
  const N = 10;
  geo.solveCalibration(raw, k);
  const t0 = performance.now();
  for (let i = 0; i < N; i++) cal = geo.solveCalibration(raw, k);
  const ms = (performance.now() - t0) / N;
  const metric = geo.toMetricDepth(raw, cal);
  const mask = geo.floorMask(raw, k, cal);
  writeFileSync(join(out, name + '.metric.bin'), Buffer.from(metric.data.buffer));
  writeFileSync(join(out, name + '.floor.bin'), Buffer.from(mask.data.buffer));
  const kRaw = geo.scaleIntrinsics(k, raw.width, raw.height);
  writeFileSync(join(out, name + '.calib.json'), JSON.stringify({ ...cal, width: raw.width, height: raw.height, k: kRaw, R: geo.worldFromCamRotation(cal.upCam), imageWidth: meta.imageWidth, imageHeight: meta.imageHeight }));
  const sorted = Float32Array.from(metric.data).sort();
  const q = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  console.log(
    `${name}: ${ms.toFixed(1)} ms  pitch ${(cal.pitch * DEG).toFixed(1)}°  roll ${(cal.roll * DEG).toFixed(1)}°  a ${cal.a.toFixed(4)} b ${cal.b.toFixed(4)}  h ${cal.cameraHeight.toFixed(2)} (${cal.scaleSource})` +
      `  floorConf ${cal.floorConfidence.toFixed(2)} floorFrac ${cal.floorFraction.toFixed(3)} wallFrac ${cal.wallFraction.toFixed(3)} rms ${(cal.floorRms * 100).toFixed(1)}cm fallback ${cal.fallback}` +
      `  depth p1/p50/p99 ${q(0.01).toFixed(2)}/${q(0.5).toFixed(2)}/${q(0.99).toFixed(2)} m`,
  );
}

// ---- room1 metric plausibility: interior doors are ~2.03 m (80 in), ceiling ~2.4 m ----------
if (names.includes('room1')) {
  const { meta, raw } = load('room1');
  const k = geo.defaultIntrinsics(meta.imageWidth, meta.imageHeight, FOCAL.room1);
  const doors = { left: [[1050, 312], [1050, 708]], right: [[1200, 303], [1200, 718]] };
  const ceilingY = (cal) => {
    const z = geo.toMetricDepth(raw, cal);
    const ys = [];
    for (let v = 20; v <= 70; v += 5)
      for (let u = 600; u <= 760; u += 8) ys.push(geo.camToWorld(geo.unproject(u, v, geo.sampleDepth(z, u, v, k.width, k.height), k), cal)[1]);
    ys.sort((a, b) => a - b);
    return ys[ys.length >> 1];
  };
  const report = (label, cal) => {
    const z = geo.toMetricDepth(raw, cal);
    const l = geo.measureDistance(doors.left[0], doors.left[1], z, k);
    const r = geo.measureDistance(doors.right[0], doors.right[1], z, k);
    console.log(`room1 [${label}] h ${cal.cameraHeight.toFixed(3)} m (${cal.scaleSource}) pitch ${(cal.pitch * DEG).toFixed(1)}°: left door ${l.toFixed(3)} m, right door ${r.toFixed(3)} m, ceiling ${ceilingY(cal).toFixed(3)} m`);
  };
  report('assumed height', geo.solveCalibration(raw, k));
  report('left door = 2.03 reference', geo.solveCalibration(raw, k, { references: [{ p0: doors.left[0], p1: doors.left[1], length: 2.03 }] }));
  report('both doors = 2.03 references', geo.solveCalibration(raw, k, { references: [{ p0: doors.left[0], p1: doors.left[1], length: 2.03 }, { p0: doors.right[0], p1: doors.right[1], length: 2.03 }] }));
}
