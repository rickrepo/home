// Headless-Chromium functional test of src/capture with Chromium's fake camera.
//   node tests/capture/run.mjs
import os from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import { createRequire } from 'node:module';
import { execSync } from 'node:child_process';

// Playwright is installed globally (not a project dependency); ESM `import` ignores global roots, so resolve by hand.
function loadPlaywright() {
  const require = createRequire(import.meta.url);
  const roots = [undefined, ...(process.env.NODE_PATH ?? '').split(path.delimiter).filter(Boolean)];
  try { roots.push(execSync('npm root -g', { encoding: 'utf8' }).trim()); } catch { /* ignore */ }
  for (const r of roots) {
    try { return require(r ? path.join(r, 'playwright') : 'playwright'); } catch { /* next */ }
  }
  throw new Error('playwright not found (expected a global install)');
}
const { chromium } = loadPlaywright();

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const PORT = 5312;
const URL_ = `http://localhost:${PORT}/tests/capture/index.html`;

let failures = 0;
const results = [];
function check(name, cond, detail = '') {
  results.push({ name, ok: !!cond });
  if (!cond) failures++;
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
}

async function waitForServer(timeoutMs = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try { const r = await fetch(URL_); if (r.ok) return; } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('vite did not start');
}

// Vite dev server on port 5312. Started through the JS API rather than `npx vite` so that it can run next to
// other dev servers of this project (the CLI refuses a second instance) with its own cache dir, no file
// watcher/HMR and no dependency pre-bundling (src/capture has no npm dependencies).
const { createServer } = await import(pathToFileURL(path.join(ROOT, 'node_modules/vite/dist/node/index.js')).href);
const vite = await createServer({
  configFile: false, root: ROOT, logLevel: 'warn',
  cacheDir: path.join(os.tmpdir(), 'restage-capture-test-vite'),
  server: { port: PORT, strictPort: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
});
await vite.listen();
const viteLog = '';
const killVite = () => vite.close().catch(() => {});

let browser;
try {
  await waitForServer();
  browser = await chromium.launch({
    headless: true,
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--autoplay-policy=no-user-gesture-required'],
  });
  const ctx = await browser.newContext({ viewport: { width: 412, height: 915 } });
  const page = await ctx.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()); });
  page.on('pageerror', (e) => console.log('  [pageerror]', e.message));
  await page.goto(URL_);
  await page.waitForFunction(() => window.ready === true, null, { timeout: 30000 });

  // ---- capabilities ---------------------------------------------------------
  const caps = await page.evaluate(() => window.capture.detectCapabilities());
  console.log('  capabilities:', JSON.stringify(caps));
  check('detectCapabilities returns', caps && typeof caps === 'object');
  check('caps: secureContext + getUserMedia on localhost', caps.secureContext && caps.getUserMedia);
  check('caps: platform desktop, mediaRecorder, mime', caps.platform === 'desktop' && caps.mediaRecorder && /webm|mp4/.test(caps.recorderMimeType ?? ''), caps.recorderMimeType);
  check('caps: all required keys present', ['webgpu', 'webxrAr', 'webxrDepth', 'imageCapture', 'webCodecs', 'requestVideoFrameCallback', 'deviceOrientation',
    'orientationNeedsPermission', 'wakeLock', 'opfs', 'offscreenCanvas', 'standalonePwa'].every((k) => typeof caps[k] === 'boolean'));

  // ---- camera start / state -------------------------------------------------
  const started = await page.evaluate(async () => {
    const { CameraSession } = window.capture;
    const cam = new CameraSession(document.getElementById('v'));
    window.cam = cam;
    window.stateChanges = 0;
    cam.onStateChange = () => { window.stateChanges++; };
    const lensesBefore = (await cam.listLenses()).length;
    const state = await cam.start();
    const v = document.getElementById('v');
    return { state, same: JSON.stringify(cam.state) === JSON.stringify(state), vw: v.videoWidth, vh: v.videoHeight, changes: window.stateChanges,
      lenses: await cam.listLenses(), lensesBefore, settings: cam.videoTrack.getSettings(), caps: cam.videoTrack.getCapabilities() };
  });
  console.log('  state:', JSON.stringify(started.state));
  console.log('  track settings:', JSON.stringify(started.settings));
  console.log('  track capabilities:', JSON.stringify(started.caps));
  check('start() resolves with dimensions', started.state.width > 0 && started.state.height > 0, `${started.state.width}x${started.state.height}`);
  check('state matches video element + getter', started.same && started.state.width === started.vw && started.state.height === started.vh);
  check('onStateChange fired', started.changes >= 1);
  check('listLenses returns the fake device, state.lens set', started.lenses.length >= 1 && !!started.state.lens?.deviceId, JSON.stringify(started.lenses));
  check('start() picked the highest fake-camera resolution (≥1280 wide)', started.state.width >= 1280);

  // ---- grabFrame ------------------------------------------------------------
  const grab = await page.evaluate(async () => {
    const cam = window.cam;
    const { videoToBitmap } = window.capture;
    const full = await cam.grabFrame();
    const small = await cam.grabFrame(256);
    const viaCanvas = await videoToBitmap(document.getElementById('v'), 256, true);
    // non-black?
    const c = new OffscreenCanvas(small.width, small.height); const x = c.getContext('2d'); x.drawImage(small, 0, 0);
    const d = x.getImageData(0, 0, small.width, small.height).data; let sum = 0; for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
    const t0 = performance.now(); for (let i = 0; i < 10; i++) (await cam.grabFrame(512)).close(); const ms = (performance.now() - t0) / 10;
    return { fw: full.width, fh: full.height, sw: small.width, sh: small.height, cw: viaCanvas.width, ch: viaCanvas.height, mean: sum / (d.length / 4 * 3), ms };
  });
  check('grabFrame full resolution', grab.fw === started.state.width && grab.fh === started.state.height);
  check('grabFrame(maxSize) downsizes, aspect kept', Math.max(grab.sw, grab.sh) === 256 && Math.abs(grab.sw / grab.sh - grab.fw / grab.fh) < 0.02, `${grab.sw}x${grab.sh}`);
  check('canvas fallback path gives the same size', grab.cw === grab.sw && grab.ch === grab.sh);
  check('frame has picture content', grab.mean > 5, `mean=${grab.mean.toFixed(1)}, grabFrame(512) ${grab.ms.toFixed(1)} ms`);

  // ---- controls (fake device exposes zoom/torch/exposure; real hardware differs) ----
  const ctl = await page.evaluate(async () => {
    const cam = window.cam; const out = { before: cam.state.zoom, torchAvailable: cam.state.torchAvailable };
    if (cam.state.zoom) { const z = cam.state.zoom; await cam.setZoom((z.min + z.max) / 2); out.after = cam.state.zoom; out.factor = cam.zoomFactor; out.fZoomed = cam.intrinsicsFor().fx; await cam.setZoom(z.min); out.fBase = cam.intrinsicsFor().fx; }
    await cam.setZoom(1e9); await cam.setZoom(cam.state.zoom?.min ?? 1);
    await cam.setTorch(true); out.torch = cam.state.torch; await cam.setTorch(false);
    await cam.setExposureCompensation(0.5); out.ec = cam.state.exposureCompensation;
    out.focus = await cam.focusAt(0.3, 0.6); await cam.resetFocus();
    return out;
  });
  console.log('  controls:', JSON.stringify(ctl));
  check('setZoom/setTorch/setExposureCompensation/focusAt never throw', true);
  if (ctl.before) check('setZoom changes zoom and scales intrinsics', ctl.after.value > ctl.before.value && Math.abs(ctl.fZoomed / ctl.fBase - ctl.factor) < 1e-6, `factor ${ctl.factor}`);
  else console.log('SKIP  zoom not exposed by the fake device in this Chromium');

  // ---- captureStill ---------------------------------------------------------
  const still = await page.evaluate(async () => {
    const cam = window.cam;
    const one = async (opts) => {
      const s = await cam.captureStill(opts);
      const dec = await createImageBitmap(s.blob);
      return { w: s.width, h: s.height, bw: s.bitmap.width, bh: s.bitmap.height, dw: dec.width, dh: dec.height, size: s.blob.size, type: s.blob.type, k: s.intrinsics, source: s.source };
    };
    return { auto: await one(), frame: await one({ preferVideoFrame: true }) };
  });
  console.log('  still:', JSON.stringify(still));
  for (const [name, s] of Object.entries(still)) {
    check(`captureStill(${name}) dims consistent (bitmap, blob, reported)`, s.w === s.bw && s.h === s.bh && s.dw === s.w && s.dh === s.h && s.w >= started.state.width, `${s.w}x${s.h} via ${s.source}`);
    check(`captureStill(${name}) jpeg blob`, s.size > 1000 && /jpeg/.test(s.type));
    const L = Math.max(s.w, s.h), S = Math.min(s.w, s.h);
    const expectF = (26 / 43.27) * Math.max(L, S * 4 / 3) * 1.25;
    const hfovLong = 2 * Math.atan(L / (2 * s.k.fx)) * 180 / Math.PI;
    check(`captureStill(${name}) intrinsics sane`, s.k.width === s.w && s.k.height === s.h && s.k.cx === s.w / 2 && s.k.cy === s.h / 2 && s.k.fx === s.k.fy
      && Math.abs(s.k.fx - expectF) < 1e-6 && hfovLong > 60 && hfovLong < 72, `fx=${s.k.fx.toFixed(1)} long-side fov=${hfovLong.toFixed(1)}°`);
  }
  check('captureStill videoFrame source when preferVideoFrame', still.frame.source === 'videoFrame');
  if (caps.imageCapture) check('captureStill uses takePhoto when ImageCapture exists', still.auto.source === 'takePhoto');

  // ---- recording → extractVideoFrames → grabVideoFrameAt ---------------------
  const rec = await page.evaluate(async () => {
    const cam = window.cam;
    const r = cam.startRecording();
    await new Promise((res) => setTimeout(res, 3200));
    const mid = r.elapsedMs;
    const blob = await r.stop();
    const again = await r.stop();
    window.recBlob = blob;
    const frames = [];
    let concurrent = 0, maxConcurrent = 0;
    const info = await window.capture.extractVideoFrames(blob, {
      fps: 3, maxSize: 320,
      onFrame: async (f) => {
        concurrent++; maxConcurrent = Math.max(maxConcurrent, concurrent);
        const c = new OffscreenCanvas(f.bitmap.width, f.bitmap.height); const x = c.getContext('2d'); x.drawImage(f.bitmap, 0, 0);
        const d = x.getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 16) h = (h * 31 + d[i]) | 0;
        frames.push({ time: f.time, index: f.index, total: f.total, w: f.bitmap.width, h: f.bitmap.height, hash: h });
        f.bitmap.close();
        await new Promise((res) => setTimeout(res, 20));      // backpressure probe
        concurrent--;
      },
    });
    // maxFrames cap spreads frames over the whole clip
    const capped = [];
    const info2 = await window.capture.extractVideoFrames(blob, { fps: 30, maxFrames: 4, maxSize: 160, onFrame: (f) => { capped.push(f.time); f.bitmap.close(); } });
    // abort
    const ac = new AbortController(); let aborted = null, n = 0;
    try { await window.capture.extractVideoFrames(blob, { maxSize: 160, signal: ac.signal, onFrame: (f) => { f.bitmap.close(); if (++n === 2) ac.abort(); } }); } catch (e) { aborted = e.name; }
    const t = frames[Math.floor(frames.length / 2)].time;
    const full = await window.capture.grabVideoFrameAt(blob, t);
    const small = await window.capture.grabVideoFrameAt(blob, t, 200);
    const leftover = document.querySelectorAll('video').length;
    return { mid, size: blob.size, type: blob.type, sameBlob: again === blob, mime: r.mimeType, elapsedAfter: r.elapsedMs, info, frames, maxConcurrent, capped, info2, aborted, abortN: n,
      full: { w: full.width, h: full.height }, small: { w: small.width, h: small.height }, leftover };
  });
  console.log('  recording:', JSON.stringify({ ...rec, frames: rec.frames.map((f) => +f.time.toFixed(3)) }));
  check('startRecording → blob', rec.size > 10000 && /video\/(webm|mp4)/.test(rec.type), `${rec.size} bytes ${rec.mime}`);
  check('elapsedMs tracks time and freezes after stop; stop() idempotent', rec.mid > 3000 && rec.mid < 4500 && rec.elapsedAfter >= rec.mid && rec.elapsedAfter < rec.mid + 500 && rec.sameBlob);
  check('extractVideoFrames: duration recovered (webm has none in its header)', rec.info.duration > 2.5 && rec.info.duration < 4.5, `${rec.info.duration.toFixed(2)} s`);
  check('extractVideoFrames: source size reported', rec.info.width === started.state.width && rec.info.height === started.state.height);
  check('extractVideoFrames: ~fps·duration frames', rec.info.frames === rec.frames.length && rec.frames.length >= 7 && rec.frames.length <= 13, `${rec.frames.length} frames`);
  check('extractVideoFrames: strictly increasing times, sequential indices', rec.frames.every((f, i) => f.index === i && (i === 0 || f.time > rec.frames[i - 1].time)));
  check('extractVideoFrames: frames downscaled to maxSize', rec.frames.every((f) => Math.max(f.w, f.h) === 320));
  check('extractVideoFrames: frames differ (really seeking)', new Set(rec.frames.map((f) => f.hash)).size >= rec.frames.length - 1);
  check('extractVideoFrames: spans the clip', rec.frames[0].time < 0.5 && rec.frames.at(-1).time > rec.info.duration - 0.7);
  check('extractVideoFrames: onFrame awaited (backpressure)', rec.maxConcurrent === 1);
  check('extractVideoFrames: maxFrames spreads evenly', rec.capped.length === 4 && rec.capped[3] - rec.capped[0] > rec.info2.duration * 0.6, JSON.stringify(rec.capped.map((t) => +t.toFixed(2))));
  check('extractVideoFrames: AbortSignal', rec.aborted === 'AbortError' && rec.abortN === 2);
  check('grabVideoFrameAt full + maxSize', rec.full.w === started.state.width && rec.full.h === started.state.height && Math.max(rec.small.w, rec.small.h) === 200);
  check('hidden <video> elements cleaned up', rec.leftover === 1);

  // ---- resolution option, lens switch, stop ----------------------------------
  const sw = await page.evaluate(async () => {
    const cam = window.cam;
    const s720 = await cam.start({ preferResolution: '720p' });
    const lens = (await cam.listLenses())[0];
    const sLens = await cam.switchLens(lens.deviceId);
    let badErr = null;
    try { await cam.switchLens('no-such-device-id'); } catch (e) { badErr = e.message; }
    const afterBad = cam.state ? { w: cam.state.width } : null;
    const track = cam.videoTrack;
    cam.stop();
    let grabErr = null; try { await cam.grabFrame(); } catch (e) { grabErr = e.message; }
    return { s720, sLens, badErr, afterBad, stopped: cam.state === null && (!track || track.readyState === 'ended'), grabErr };
  });
  check("start({preferResolution:'720p'})", sw.s720.width === 1280 && sw.s720.height === 720, `${sw.s720.width}x${sw.s720.height}`);
  check('switchLens(deviceId) restarts on that device', sw.sLens.lens.deviceId.length > 0 && sw.sLens.width > 0);
  check('unknown deviceId fails soft (falls back to a working camera)', sw.badErr === null && sw.afterBad?.w > 0, String(sw.badErr));
  check('stop() ends the track, clears state; grabFrame rejects with a message', sw.stopped && /not running/i.test(sw.grabErr ?? ''));

  // ---- permission denied → displayable error ---------------------------------
  // (Headless Chromium has no way to really deny the prompt, so getUserMedia is stubbed to reject like a denial.)
  {
    const msg = await page.evaluate(async () => {
      const md = navigator.mediaDevices, orig = md.getUserMedia;
      let calls = 0;
      md.getUserMedia = () => { calls++; return Promise.reject(new DOMException('Permission denied', 'NotAllowedError')); };
      try { await new window.capture.CameraSession(document.getElementById('v')).start(); return null; }
      catch (e) { return { m: e.message, n: e.name, isError: e instanceof Error, calls }; }
      finally { md.getUserMedia = orig; }
    });
    check('permission denied → Error with displayable message, no pointless retries', !!msg && msg.isError && /denied/i.test(msg.m) && msg.calls === 1, JSON.stringify(msg));
    const over = await page.evaluate(async () => {
      const md = navigator.mediaDevices, orig = md.getUserMedia.bind(md);
      let calls = 0;
      md.getUserMedia = (c) => (++calls <= 2 ? Promise.reject(new DOMException('nope', 'OverconstrainedError')) : orig(c));
      const cam = new window.capture.CameraSession(document.getElementById('v'));
      try { const s = await cam.start(); return { ok: s.width > 0, calls }; } catch (e) { return { ok: false, m: e.message, calls }; }
      finally { cam.stop(); md.getUserMedia = orig; }
    });
    check('OverconstrainedError → retried with relaxed constraints', over.ok && over.calls === 3, JSON.stringify(over));
  }

  // ---- MotionSensor event plumbing (synthetic events; no real sensor in headless) ----
  const probe = await page.evaluate(async () => {
    const f = window.DeviceOrientationEvent?.requestPermission;
    if (typeof f !== 'function') return 'absent';
    try { return 'resolved:' + (await window.DeviceOrientationEvent.requestPermission()); } catch (e) { return 'rejected:' + e.name; }
  });
  console.log('  DeviceOrientationEvent.requestPermission in this Chromium:', probe);
  const motion = await page.evaluate(async () => {
    const { MotionSensor } = window.capture;
    const silent = new MotionSensor({ firstEventTimeoutMs: 300 });
    const noEvents = await silent.start(); silent.stop();
    const m = new MotionSensor();
    const got = [];
    m.onUpdate = (a) => got.push(a);
    const p = m.start();
    const fire = (alpha, beta, gamma) => window.dispatchEvent(new DeviceOrientationEvent('deviceorientation', { alpha, beta, gamma, absolute: false }));
    setTimeout(() => fire(0, 90, 0), 200);
    const ok = await p;
    await new Promise((r) => setTimeout(r, 100));
    fire(350, 60, 0);                       // turned right 10° and pitched 30° down within ~100 ms
    const latest = m.latest;
    m.stop();
    fire(0, 0, 0);
    return { needs: MotionSensor.needsPermission(), noEvents, ok, n: got.length, first: got[0], latest, sameAfterStop: m.latest === latest };
  });
  check('MotionSensor.needsPermission() mirrors requestPermission presence', motion.needs === (probe !== 'absent'), String(motion.needs));
  check('MotionSensor.start() resolves false when no sensor events arrive', motion.noEvents === false);
  check('MotionSensor: synthetic deviceorientation → attitude', motion.ok === true && motion.n === 2
    && Math.abs(motion.first.upCam[1] + 1) < 1e-9 && Math.abs(motion.latest.upCam[1] + Math.cos(Math.PI / 6)) < 1e-9 && Math.abs(motion.latest.upCam[2] + 0.5) < 1e-9);
  check('MotionSensor: angularSpeed estimated from successive attitudes, stop() detaches', motion.latest?.angularSpeed > 0.5 && motion.sameAfterStop, `ω≈${motion.latest?.angularSpeed.toFixed(2)} rad/s`);

  // ---- ScanGuide sweep with simulated attitudes -------------------------------
  const scan = await page.evaluate(() => {
    const { ScanGuide, attitudeFromEuler, intrinsicsFromFocal35, fovFromIntrinsics, wrapAngle } = window.capture;
    const { hfov, vfov } = fovFromIntrinsics(intrinsicsFromFocal35(26, 1080, 1920));
    const g = new ScanGuide(hfov, vfov);
    const D = Math.PI / 180;
    const att = (yaw, pitch, t, speed) => ({ ...attitudeFromEuler(-yaw / D, 90 + pitch / D, 0, 0), angularSpeed: speed, timestamp: t });
    let yaw = -1, pitch = 0.3, t = 0, shots = 0; const hints = new Set(); const cov = [];
    for (let i = 0; i < 30000 && g.coverage < 1; i++) {
      t += 16;
      const dyaw = 0, r = g.update(att(yaw, pitch, t, 0));
      hints.add(r.hint);
      if (r.shouldCapture) { g.markCaptured(r.shouldCapture); shots++; cov.push(r.coverage); continue; }
      if (!r.next) break;
      const sy = Math.max(-0.03, Math.min(0.03, wrapAngle(r.next.yaw - r.current.yaw)));
      const sp = Math.max(-0.03, Math.min(0.03, r.next.pitch - r.current.pitch));
      yaw += sy; pitch += sp;
      if (sy || sp) hints.add(g.update(att(yaw, pitch, t + 1, Math.hypot(sy, sp) / 0.016)).hint);
    }
    const end = g.update(att(yaw, pitch, t + 50, 0));
    return { hfov: hfov / D, vfov: vfov / D, targets: g.targets.length, shots, coverage: g.coverage, hints: [...hints], endHint: end.hint, simSeconds: t / 1000 };
  });
  console.log('  scan:', JSON.stringify(scan));
  check('ScanGuide sweeps to 100 % coverage with simulated attitudes', scan.coverage === 1 && scan.shots === scan.targets && scan.endHint === 'done', `${scan.targets} targets in ${scan.simSeconds.toFixed(0)} simulated s`);
  check('ScanGuide emitted turn / tilt / hold / capturing hints', ['capturing', 'hold-steady', 'tilt-down', 'tilt-up'].every((h) => scan.hints.includes(h)) && (scan.hints.includes('turn-left') || scan.hints.includes('turn-right')), scan.hints.join(','));

  // ---- keepAwake --------------------------------------------------------------
  const awake = await page.evaluate(async () => { const rel = await window.capture.keepAwake(); const t = typeof rel; rel(); rel(); return t; });
  check('keepAwake resolves to a release function', awake === 'function');
} catch (e) {
  failures++;
  console.error('FATAL', e);
  if (viteLog) console.error('--- vite log ---\n' + viteLog.slice(-2000));
} finally {
  await browser?.close().catch(() => {});
  await killVite();
}

console.log(`\n${results.filter((r) => r.ok).length}/${results.length} checks passed${failures ? `, ${failures} FAILED` : ''}`);
process.exit(failures ? 1 : 0);
