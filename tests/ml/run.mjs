// End-to-end check of src/ml in headless Chromium.
//   node tests/ml/run.mjs [--coi] [--webgpu] [--no-matte] [--query "depth=fp32&segEnc=fp32"] [--tag name]
// Starts a Vite dev server on :5311, opens tests/ml/index.html, runs depth / segmentation / matte
// on the fixture photos, asserts sanity and writes visualisations to $ML_OUT (default: scratchpad).
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
// Playwright is installed globally (NODE_PATH); ESM `import` ignores NODE_PATH, `require` honours it.
const { chromium } = createRequire(import.meta.url)('playwright');

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const OUT = process.env.ML_OUT || '/tmp/claude-0/s/617848974442/scratchpad/ml';
const PORT = 5311;
const args = process.argv.slice(2);
const flag = (n) => args.includes(n);
const opt = (n, d) => (args.includes(n) ? args[args.indexOf(n) + 1] : d);
const tag = opt('--tag', flag('--webgpu') ? 'webgpu' : flag('--coi') ? 'wasm-mt' : 'wasm');
const query = opt('--query', '');
mkdirSync(OUT, { recursive: true });

const failures = [];
const check = (ok, msg) => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${msg}`); if (!ok) failures.push(msg); };
const save = (name, dataUrl) => {
  const f = `${OUT}/${tag}-${name}.png`;
  writeFileSync(f, Buffer.from(dataUrl.split(',')[1], 'base64'));
  return f;
};
const mb = (b) => (b / 1e6).toFixed(1);

// Run vite's bin directly (not through npx) so that killing the child really stops the server.
const viteArgs = [resolve(ROOT, 'node_modules/vite/bin/vite.js'), '--port', String(PORT), '--strictPort'];
if (flag('--coi')) viteArgs.push('--config', 'tests/ml/vite.coi.config.ts');
const vite = spawn(process.execPath, viteArgs, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
let viteLog = '';
vite.stdout.on('data', (d) => (viteLog += d));
vite.stderr.on('data', (d) => (viteLog += d));
const stop = () => { try { vite.kill('SIGTERM'); } catch {} };
process.on('exit', stop);

async function waitForServer() {
  for (let i = 0; i < 120 && vite.exitCode === null; i++) {
    if (/Local:/.test(viteLog)) break;
    await new Promise((r) => setTimeout(r, 100));
  }
  if (vite.exitCode !== null) throw new Error('vite failed to start (is port ' + PORT + ' in use?):\n' + viteLog);
  for (let i = 0; i < 120; i++) {
    try { const r = await fetch(`http://localhost:${PORT}/tests/ml/index.html`); if (r.ok) return; } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('vite did not start:\n' + viteLog);
}

let browser;
try {
  await waitForServer();
  const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
  const launch = { args: [] };
  if (proxy) launch.proxy = { server: proxy, bypass: 'localhost,127.0.0.1' };
  if (flag('--webgpu')) {
    launch.args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader',
      '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist');
  }
  browser = await chromium.launch(launch);
  const page = await browser.newPage();
  const requests = [];
  page.on('request', (r) => requests.push(r.url()));
  page.context().on('request', (r) => requests.push(r.url()));
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning' || /^\[ml\]/.test(m.text())) console.log(`  [browser ${m.type()}] ${m.text().slice(0, 300)}`); });
  page.on('pageerror', (e) => console.log('  [pageerror]', e.message));
  page.on('worker', (w) => console.log('  [worker]', w.url().slice(0, 120)));

  const params = new URLSearchParams(query);
  if (!flag('--webgpu') && !params.has('device') && !flag('--auto')) params.set('device', 'wasm');
  await page.goto(`http://localhost:${PORT}/tests/ml/index.html?${params}`);
  await page.waitForFunction(() => !!window.mlTest, null, { timeout: 60000 });
  const T = { timeout: 15 * 60 * 1000 };
  page.setDefaultTimeout(T.timeout);
  const call = (fn, a = []) => page.evaluate(([fn, a]) => window.mlTest[fn](...a), [fn, a]);
  const drainProgress = async (label) => {
    const ps = await call('progress');
    const dl = {};
    for (const p of ps) if (p.stage === 'download') dl[p.model] = p;
    for (const [m, p] of Object.entries(dl)) console.log(`  download progress ${m}: ${mb(p.loaded)}/${mb(p.total)} MB (${ps.filter((x) => x.stage === 'download' && x.model === m).length} events)`);
    return ps;
  };

  console.log(`== ${tag} ${params} crossOriginIsolated=${await page.evaluate(() => crossOriginIsolated)}`);
  const backend = await call('backend');
  console.log('backend:', JSON.stringify(backend));
  if (flag('--webgpu')) check(backend.device === 'webgpu', 'webgpu adapter found');

  /* ---------------- errors ---------------- */
  const errs = await call('errors');
  console.log('errors:', JSON.stringify(errs, null, 1));
  check(/segmentSetImage/.test(errs.noImage), 'segmentPoints before segmentSetImage rejects');
  check(/does not match/.test(errs.badImage), 'malformed image rejects');
  check(/device/.test(errs.aliveAfter), 'worker alive after failed jobs');
  check(/disposed/.test(errs.disposed) && /disposed/.test(errs.afterDispose), 'dispose rejects pending + later calls');

  if (flag('--restart-test')) {
    // WebGPU embedding -> WebGPU failure in a depth job -> worker restarts on WASM -> the cached
    // embedding must still decode. (Use with --webgpu --query "debugFail=destroy-device&debugFailOn=depth")
    const s = await call('segSet', ['room1.jpg']);
    console.log(`segSet room1 (webgpu): ${s.ms.toFixed(0)} ms`);
    console.log('backend before:', JSON.stringify(await call('backend')));
    const d = await call('depth', ['room1.jpg']);
    console.log(`depth after forced failure: ${d.ms.toFixed(0)} ms ${d.width}x${d.height} -> ${save('depth-room1', d.png)}`);
    const b = await call('backend');
    console.log('backend after:', JSON.stringify(b));
    check(b.device === 'wasm' && /fell back/.test(b.note || ''), 'WebGPU failure -> worker restarted on WASM, reported in note');
    check(d.finite && d.bottomMean > d.upperMean * 1.5, 'the failed depth job was retried transparently and is sane');
    const tap = { x: 885, y: 765, label: 1 };
    const m = await call('segPoints', [[tap], undefined, [[tap.x, tap.y], [5, 5]]]);
    console.log(`tap after restart: ${m.ms.toFixed(0)} ms area ${m.area.toFixed(4)} bbox ${m.bbox} -> ${save('seg-ottoman', m.png)}`);
    check(m.probes[0] > 200 && m.area > 0.008 && m.area < 0.035, 'SAM embedding survived the restart');
    throw new Error('restart-test done');
  }
  const only = opt('--only', '');
  const m1 = { bbox: [703, 538, 1040, 868] };
  /* ---------------- depth ---------------- */
  if (!only || only === 'depth') {
  let t = Date.now();
  const tLoadDepth = await call('preload', [['depth']]);
  let ps = await drainProgress();
  check(ps.some((p) => p.stage === 'download' && p.model === 'depth' && p.total > 1e6 && p.loaded === p.total), 'depth download progress reported in bytes');
  console.log(`depth load (download+session): ${tLoadDepth.toFixed(0)} ms`);
  for (const name of flag('--quick') ? ['room1.jpg'] : ['room1.jpg', 'room2.jpg', 'lounge.jpg', 'office.jpg']) {
    const d = await call('depth', [name]);
    const f = save(`depth-${name.replace('.jpg', '')}`, d.png);
    console.log(`depth ${name}: ${d.ms.toFixed(0)} ms, ${d.width}x${d.height} (image ${d.imageW}x${d.imageH}), range ${d.min.toFixed(2)}..${d.max.toFixed(2)}, bottom ${d.bottomMean.toFixed(2)} upper ${d.upperMean.toFixed(2)} -> ${f}`);
    if (name === 'room1.jpg') {
      check(d.finite && d.kind === 'relative-disparity', 'depth finite, relative-disparity');
      check(Math.max(d.width, d.height) <= 532 && Math.abs(d.width / d.height - d.imageW / d.imageH) < 0.05, `depth aspect ${d.width}x${d.height} matches image`);
      check(d.bottomMean > d.upperMean * 1.5, 'floor (bottom) disparity > far wall disparity');
      check(d.bitmapDetached, 'ImageBitmap input was transferred (caller copy detached)');
    }
  }
  if (!flag('--quick')) {
    const d2 = await call('depth', ['room1.jpg']);
    console.log(`depth room1 (warm): ${d2.ms.toFixed(0)} ms`);
  }

  }
  /* ---------------- segmentation ---------------- */
  if (!only || only === 'seg') {
  const tLoadSeg = await call('preload', [['segment']]);
  await drainProgress();
  console.log(`segment load: ${tLoadSeg.toFixed(0)} ms`);
  const s = await call('segSet', ['room1.jpg']);
  console.log(`segSet room1: ${s.ms.toFixed(0)} ms key=${s.key} ${s.width}x${s.height}`);
  const k = s.width / 500;
  const tap = { x: 295 * k, y: 255 * k, label: 1 };
  Object.assign(m1, await call('segPoints', [[tap], undefined, [[tap.x, tap.y], [5, 5]]]));
  console.log(`tap ottoman: ${m1.ms.toFixed(0)} ms score ${m1.score.toFixed(3)} cand ${m1.candidate} scores ${m1.scores.map((x) => x.toFixed(2))} areas ${m1.areas.map((x) => x.toFixed(3))} area ${m1.area.toFixed(4)} bbox ${m1.bbox} soft ${m1.softFraction.toFixed(4)} -> ${save('seg-ottoman', m1.png)}`);
  save('seg-ottoman-mask', m1.maskPng);
  check(m1.width === s.width && m1.height === s.height, 'mask is full image resolution');
  check(m1.probes[0] > 200 && m1.probes[1] < 20, 'mask on at tap, off in the corner');
  check(m1.area > 0.008 && m1.area < 0.035, `ottoman mask compact, ottoman only (area ${m1.area.toFixed(3)})`);
  check(m1.bbox[0] > 650 && m1.bbox[2] < 1080 && m1.bbox[1] > 600 && m1.bbox[3] < 900, `ottoman bbox plausible (${m1.bbox})`);
  check(m1.softFraction > 0, 'mask has soft (non-binary) edge values');

  // second tap: add the armchair (include) -> area grows
  const chair = { x: 244 * k, y: 207 * k, label: 1 }; // left arm of the armchair
  const m2 = await call('segPoints', [[tap, chair], undefined, [[tap.x, tap.y], [chair.x, chair.y]]]);
  console.log(`+include chair: ${m2.ms.toFixed(0)} ms score ${m2.score.toFixed(3)} cand ${m2.candidate} scores ${m2.scores.map((x) => x.toFixed(2))} areas ${m2.areas.map((x) => x.toFixed(3))} area ${m2.area.toFixed(4)} bbox ${m2.bbox} -> ${save('seg-ottoman+chair', m2.png)}`);
  check(m2.probes[0] > 127 && m2.probes[1] > 127 && m2.area > m1.area * 1.3, 'second include tap grows the mask to cover both');

  // exclude tap: chair selected, ottoman excluded
  const m3 = await call('segPoints', [[chair, { ...tap, label: 0 }], undefined, [[tap.x, tap.y], [chair.x, chair.y]]]);
  console.log(`chair - ottoman: ${m3.ms.toFixed(0)} ms score ${m3.score.toFixed(3)} cand ${m3.candidate} scores ${m3.scores.map((x) => x.toFixed(2))} areas ${m3.areas.map((x) => x.toFixed(3))} area ${m3.area.toFixed(4)} bbox ${m3.bbox} -> ${save('seg-chair-minus-ottoman', m3.png)}`);
  check(m3.probes[0] < 127 && m3.probes[1] > 127 && m3.area > 0.008 && m3.area < m2.area, 'exclude tap removes the ottoman, keeps the (whole) chair');

  // box prompt
  const box = { x: m1.bbox[0] - 15, y: m1.bbox[1] - 15, width: m1.bbox[2] - m1.bbox[0] + 30, height: m1.bbox[3] - m1.bbox[1] + 30 };
  const m4 = await call('segPoints', [[], box, [[tap.x, tap.y]]]);
  console.log(`box only: ${m4.ms.toFixed(0)} ms score ${m4.score.toFixed(3)} area ${m4.area.toFixed(4)} bbox ${m4.bbox} -> ${save('seg-box', m4.png)}`);
  check(m4.probes[0] > 127 && m4.bbox[0] >= box.x - 8 && m4.bbox[2] <= box.x + box.width + 8, 'box prompt (emulated) selects the ottoman inside the box');

  const times = [];
  for (let i = 0; i < 5; i++) { const r = await call('segPoints', [[tap]]); times.push(`${r.ms.toFixed(0)} (decode ${r.decodeMs.toFixed(0)} + upsample ${r.upsampleMs.toFixed(0)})`); }
  console.log(`per tap, ${s.width}x${s.height}, total ms incl. transfer + test-page overhead: ${times.join(', ')}`);

  // other fixtures: single tap in the middle-ish for visual inspection
  for (const [name, fx, fy] of flag('--quick') ? [] : [['room2.jpg', 0.5, 0.6], ['lounge.jpg', 0.5, 0.65], ['office.jpg', 0.5, 0.6]]) {
    const ss = await call('segSet', [name]);
    const p = { x: ss.width * fx, y: ss.height * fy, label: 1 };
    const m = await call('segPoints', [[p]]);
    console.log(`seg ${name}: set ${ss.ms.toFixed(0)} ms, tap ${m.ms.toFixed(0)} ms cand ${m.candidate} scores ${m.scores.map((x) => x.toFixed(2))} areas ${m.areas.map((x) => x.toFixed(3))} -> ${save(`seg-${name.replace('.jpg', '')}`, m.png)}`);
  }

  }
  /* ---------------- matte ---------------- */
  if (!flag('--no-matte') && (!only || only === 'matte')) {
    const matteRuns = backend.matteAvailable || params.has('matte');
    if (!matteRuns) {
      const t0 = Date.now();
      const err = await call('matte', ['room1.jpg', { x: 600, y: 500, width: 500, height: 400 }]).then(() => 'NO ERROR', (e) => e.message);
      const ps = await call('progress');
      console.log(`matte unavailable: "${err.split('\n')[0]}" (${Date.now() - t0} ms)`);
      check(/needs WebGPU|not supported by this GPU/.test(err) && !ps.some((p) => p.model === 'matte'), 'matte on an unsupported device rejects immediately with a clear message, downloads nothing');
      check((await call('backend')).device === backend.device, 'worker alive (same backend) after matte rejection');
    } else {
    const crop = { x: Math.max(0, m1.bbox[0] - 60), y: Math.max(0, m1.bbox[1] - 60), width: m1.bbox[2] - m1.bbox[0] + 120, height: m1.bbox[3] - m1.bbox[1] + 120 };
    crop.width = Math.min(crop.width, 1500 - crop.x); crop.height = Math.min(crop.height, 1000 - crop.y);
    const mt = await call('matte', ['room1.jpg', crop]);
    await drainProgress();
    console.log(`matte (cold, incl. download+session) ${mt.ms.toFixed(0)} ms ${mt.width}x${mt.height} area ${mt.area.toFixed(3)} -> ${save('matte-ottoman', mt.png)}`);
    save('matte-ottoman-mask', mt.maskPng);
    check(mt.width === crop.width && mt.height === crop.height, 'matte at input resolution');
    check(mt.area > 0.1 && mt.area < 0.9, `matte covers a plausible part of the crop (${mt.area.toFixed(3)})`);
    check(mt.callerKeepsRgba, 'RgbaImage input is copied (caller keeps data)');
    const mt2 = await call('matte', ['room1.jpg', crop]);
    console.log(`matte (warm) ${mt2.ms.toFixed(0)} ms`);
    const chairCrop = { x: 150, y: 300, width: 560, height: 560 };
    const mt3 = await call('matte', ['room1.jpg', chairCrop]);
    console.log(`matte chair crop ${mt3.ms.toFixed(0)} ms area ${mt3.area.toFixed(3)} -> ${save('matte-chair', mt3.png)}`);
    }
  }

  const after = await call('backend');
  console.log('backend after run:', JSON.stringify(after));
  if (params.has('debugFail')) check(after.device === 'wasm' && /fell back/.test(after.note || ''), 'WebGPU failure -> automatic WASM fallback reported in note');

  /* ---------------- network ---------------- */
  const hosts = {};
  for (const u of new Set(requests)) { const h = new URL(u).host; hosts[h] = (hosts[h] || 0) + 1; }
  console.log('request hosts:', JSON.stringify(hosts));
  const ort = [...new Set(requests)].filter((u) => /ort-wasm/.test(u));
  console.log('ort runtime files:', ort.join('\n  '));
  check(!requests.some((u) => /jsdelivr|unpkg|cdnjs/.test(u)), 'nothing fetched from a JS CDN');
  check(ort.length > 0 && ort.every((u) => new URL(u).host === `localhost:${PORT}`), 'ORT wasm runtime served locally');
  const models = [...new Set(requests)].filter((u) => /\.onnx/.test(u)).map((u) => u.replace(/\?.*/, ''));
  console.log('model files:\n  ' + models.join('\n  '));
} catch (e) {
  if (e.message !== 'restart-test done') {
    console.error('ERROR', e);
    failures.push(String(e));
  }
} finally {
  await browser?.close();
  stop();
}
console.log(failures.length ? `\n${failures.length} FAILURE(S):\n - ${failures.join('\n - ')}` : '\nALL CHECKS PASSED');
process.exit(failures.length ? 1 : 0);
