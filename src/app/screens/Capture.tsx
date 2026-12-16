import { useEffect, useRef, useState } from 'preact/hooks';
import type { Intrinsics, Vec3 } from '../../core/types';
import { uid } from '../../core/units';
import { CameraSession, MotionSensor, ScanGuide, keepAwake, type Attitude, type CameraState, type LensInfo, type ScanTarget } from '../../capture';
import { defaultIntrinsics } from '../../geometry';
import type { ScanFrame } from '../../geometry';
import { algo } from '../algo';
import { db } from '../db';
import { canvasToBlob, drawToCanvas, toRgba } from '../img';
import { createFrame, createScene } from '../pipeline';
import { getState, go, saveRoom, saveScene, setBusy, toast, withBusy } from '../state';
import { Btn, I } from '../ui';

interface Shot { blob: Blob; rotation: number[]; upCam: Vec3; intrinsics: Intrinsics }

/** ScanGuide yaw grows turning right, so a target with larger yaw sits to the right on screen. */
const YAW_TO_SCREEN = 1;

export function Capture({ mode }: { mode: 'scene' | 'item' | 'room' }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const hudRef = useRef<HTMLCanvasElement>(null);
  const cam = useRef<CameraSession | null>(null);
  const motion = useRef<MotionSensor | null>(null);
  const guide = useRef<ScanGuide | null>(null);
  const shots = useRef<Shot[]>([]);
  const capturing = useRef(false);
  const [state, setState] = useState<CameraState | null>(null);
  const [lenses, setLenses] = useState<LensInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [motionOn, setMotionOn] = useState(false);
  const [needMotionTap, setNeedMotionTap] = useState(false);
  const [level, setLevel] = useState<{ pitch: number; roll: number } | null>(null);
  const [itemKind, setItemKind] = useState<'video' | 'photo'>('video');
  const [rec, setRec] = useState<{ stop(): Promise<Blob>; readonly elapsedMs: number } | null>(null);
  const [recMs, setRecMs] = useState(0);
  const [scan, setScan] = useState<{ coverage: number; hint: string; count: number }>({ coverage: 0, hint: 'hold-steady', count: 0 });

  const intrinsicsFor = (w: number, h: number): Intrinsics => {
    try { return cam.current!.intrinsicsFor(w, h); } catch { return defaultIntrinsics(w, h); }
  };

  const startMotion = async () => {
    const m = (motion.current ??= new MotionSensor());
    const ok = await m.start(); // called synchronously inside the tap handler (iOS requirement)
    setMotionOn(ok);
    setNeedMotionTap(false);
    if (!ok && mode === 'room') setError('Motion sensors are needed for a room scan, and this device/browser did not provide them.');
    return ok;
  };

  useEffect(() => {
    let live = true;
    let release: (() => void) | null = null;
    const session = new CameraSession(videoRef.current!);
    cam.current = session;
    session.onStateChange = (s) => live && setState({ ...s });
    session.start({ preferResolution: 'max', audio: false })
      .then(async (s) => { if (!live) return; setState(s); setLenses(await session.listLenses().catch(() => [])); })
      .catch((e) => live && setError(e?.message ?? 'Camera unavailable'));
    void keepAwake().then((r) => (live ? (release = r) : r()));
    // Works straight away where no permission is needed; otherwise (iOS) a tap is required.
    void (motion.current = new MotionSensor()).start().then((ok) => { if (!live) return; setMotionOn(ok); if (!ok && MotionSensor.needsPermission()) setNeedMotionTap(true); });

    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const a = motion.current?.latest;
      if (!a) return;
      const up = a.upCam;
      setLevel((prev) => {
        const pitch = Math.asin(Math.max(-1, Math.min(1, -up[2]))), roll = Math.atan2(up[0], -up[1]);
        return prev && Math.abs(prev.pitch - pitch) < 0.004 && Math.abs(prev.roll - roll) < 0.004 ? prev : { pitch, roll };
      });
      if (mode === 'room') scanTick(a);
    };
    raf = requestAnimationFrame(tick);
    return () => { live = false; cancelAnimationFrame(raf); session.stop(); motion.current?.stop(); release?.(); };
  }, []);

  /* ----------------------------- room scan ----------------------------- */
  const scanTick = (a: Attitude) => {
    const s = cam.current?.state;
    if (!s) return;
    if (!guide.current) {
      const k = intrinsicsFor(s.width, s.height);
      guide.current = new ScanGuide(2 * Math.atan(k.width / (2 * k.fx)), 2 * Math.atan(k.height / (2 * k.fy)));
    }
    const g = guide.current;
    const st = g.update(a);
    drawHud(g, st.current, st.next);
    if (st.shouldCapture && !capturing.current) void captureScanFrame(st.shouldCapture, a);
    setScan((p) => (p.hint === st.hint && Math.abs(p.coverage - st.coverage) < 0.005 ? p : { coverage: st.coverage, hint: st.hint, count: shots.current.length }));
  };

  const captureScanFrame = async (t: ScanTarget, a: Attitude) => {
    capturing.current = true;
    try {
      const bmp = await cam.current!.grabFrame(1024);
      const blob = await canvasToBlob(drawToCanvas(bmp, bmp.width, bmp.height), 'image/jpeg', 0.9);
      shots.current.push({ blob, rotation: [...a.rotation], upCam: [...a.upCam] as Vec3, intrinsics: intrinsicsFor(bmp.width, bmp.height) });
      bmp.close();
      guide.current!.markCaptured(t);
      navigator.vibrate?.(12);
    } catch (e) { console.warn(e); }
    capturing.current = false;
  };

  const drawHud = (g: ScanGuide, cur: { yaw: number; pitch: number }, next: ScanTarget | null) => {
    const c = hudRef.current, s = cam.current?.state;
    if (!c || !s) return;
    const w = (c.width = c.clientWidth), h = (c.height = c.clientHeight);
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, w, h);
    const k = intrinsicsFor(s.width, s.height);
    const pxPerRad = (Math.max(w, h) / Math.max(k.width, k.height)) * k.fx;
    for (const t of g.targets) {
      let dy = t.yaw - cur.yaw;
      while (dy > Math.PI) dy -= 2 * Math.PI;
      while (dy < -Math.PI) dy += 2 * Math.PI;
      if (Math.abs(dy) > 1.3) continue;
      const x = w / 2 + YAW_TO_SCREEN * Math.tan(dy) * pxPerRad, y = h / 2 - Math.tan(t.pitch - cur.pitch) * pxPerRad;
      ctx.beginPath(); ctx.arc(x, y, t === next ? 22 : 14, 0, Math.PI * 2);
      ctx.fillStyle = t.captured ? 'rgba(34,197,94,.55)' : t === next ? 'rgba(56,189,248,.9)' : 'rgba(255,255,255,.35)';
      ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = '#fff'; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(w / 2, h / 2, 30, 0, Math.PI * 2); ctx.lineWidth = 3; ctx.strokeStyle = '#fff'; ctx.stroke();
  };

  const finishScan = async () => {
    const list = shots.current;
    if (list.length < 4) return toast('Keep turning — a few more views are needed.', 'error');
    cam.current?.stop();
    setBusy('Building the room · depth 0/' + list.length, 0);
    try {
      const frames: ScanFrame[] = [];
      const ids: string[] = [];
      for (let i = 0; i < list.length; i++) {
        const sh = list[i];
        const frame = await createFrame({ image: sh.blob, intrinsics: sh.intrinsics, upCam: sh.upCam, rotation: sh.rotation, maxSize: 1024 });
        await db.put('kv', `frame:${frame.id}`, frame);
        ids.push(frame.id);
        const bmp = await createImageBitmap(sh.blob);
        const sc = 256 / Math.max(bmp.width, bmp.height);
        frames.push({ id: frame.id, color: toRgba(bmp, bmp.width * sc, bmp.height * sc), raw: frame.rawDepth!, intrinsics: frame.intrinsics, rotation: sh.rotation });
        bmp.close();
        setBusy(`Building the room · depth ${i + 1}/${list.length}`, (i + 1) / (list.length + 1));
      }
      setBusy('Building the room · fusing views', 0.97);
      const fused = await algo.fuse(frames);
      for (const id of ids) {
        const f = await db.get<any>('kv', `frame:${id}`);
        if (f && fused.calibrations[id]) { f.calibration = fused.calibrations[id]; await db.put('kv', `frame:${id}`, f); }
      }
      const { calibrations: _c, ...model } = fused;
      const room = { ...model, frameIds: ids, id: uid(), name: `Room ${getState().rooms.length + 1}`, createdAt: Date.now() };
      await saveRoom(room);
      setBusy(null);
      go({ name: 'room', id: room.id });
    } catch (e) {
      console.error(e);
      setBusy(null);
      toast(e instanceof Error ? e.message : String(e), 'error');
    }
  };

  /* --------------------------- photo / video --------------------------- */
  const shoot = async () => {
    const c = cam.current;
    if (!c) return;
    const up = motion.current?.latest?.upCam;
    if (mode === 'scene') {
      const scene = await withBusy('Understanding the room · estimating depth', async () => {
        const still = await c.captureStill();
        return createScene({ image: still.bitmap, intrinsics: still.intrinsics, upCam: up ? ([...up] as Vec3) : undefined }, `Scene ${getState().scenes.length + 1}`);
      });
      if (scene) { await saveScene(scene); go({ name: 'scene', id: scene.id }); }
    } else if (itemKind === 'photo') {
      const still = await c.captureStill();
      go({ name: 'import-item', source: still.blob, kind: 'photo', upCam: up ? ([...up] as Vec3) : undefined });
    } else if (!rec) {
      const r = c.startRecording();
      setRec(r);
      const t = setInterval(() => setRecMs(r.elapsedMs), 200);
      (r as any)._t = t;
    } else {
      clearInterval((rec as any)._t);
      const blob = await rec.stop();
      setRec(null);
      go({ name: 'import-item', source: blob, kind: 'video' });
    }
  };

  const hints: Record<string, string> = {
    'hold-steady': 'Hold steady…', 'turn-left': 'Turn left ←', 'turn-right': 'Turn right →', 'tilt-up': 'Tilt up ↑', 'tilt-down': 'Tilt down ↓', capturing: 'Captured ✓', done: 'All covered — tap Finish',
  };
  const tip = mode === 'scene'
    ? 'Stand back so plenty of floor is visible. Hold the phone upright.'
    : mode === 'item' ? (itemKind === 'video' ? 'Walk slowly around the piece, keeping all of it and some floor in view.' : 'Fit the whole piece and the floor under it in frame.')
    : 'Stand in the middle of the room. Aim the ring at each dot — it captures by itself.';

  return (
    <div class="screen capture">
      <video ref={videoRef} playsInline muted autoPlay class="cam" />
      {mode === 'room' && <canvas ref={hudRef} class="hud" />}
      <header class="bar overlay-bar">
        <Btn icon={I.back} title="Back" onClick={() => go({ name: 'home' })} />
        <span class="pill">{mode === 'scene' ? 'Room scene' : mode === 'item' ? 'Furniture' : 'Room scan'}{state ? ` · ${state.width}×${state.height}` : ''}</span>
        <span class="grow" />
        {state?.torchAvailable && <Btn icon={I.bolt} title="Light" active={!!state.torch} onClick={() => void cam.current?.setTorch(!state.torch)} />}
      </header>

      {error && <div class="cam-error"><p>{error}</p><Btn label="Back" onClick={() => go({ name: 'home' })} /></div>}
      {needMotionTap && !error && (
        <button class="pill cta" onClick={() => void startMotion()}>Tap to enable motion sensors{mode === 'room' ? ' (required)' : ' — better floor detection'}</button>
      )}

      {level && mode !== 'room' && (
        <div class={`level ${Math.abs(level.roll) < 0.035 ? 'ok' : ''}`}>
          <div class="level-line" style={{ transform: `rotate(${(-level.roll * 180) / Math.PI}deg)` }} />
          <span>{Math.round((level.pitch * 180) / Math.PI)}° {level.pitch >= 0 ? 'down' : 'up'}</span>
        </div>
      )}

      <div class="cam-bottom">
        <div class="tip">{mode === 'room' && motionOn ? `${hints[scan.hint] ?? ''} · ${Math.round(scan.coverage * 100)}% · ${shots.current.length} views` : tip}</div>
        {lenses.length > 1 && !rec && (
          <div class="seg small">
            {lenses.map((l) => (
              <button class={state?.lens?.deviceId === l.deviceId ? 'on' : ''} onClick={() => void cam.current?.switchLens(l.deviceId).then((s) => { setState({ ...s }); guide.current = null; })}>
                {l.kind === 'ultrawide' ? '0.5×' : l.kind === 'tele' ? 'Tele' : l.kind === 'wide' ? '1×' : l.label.slice(0, 8)}
              </button>
            ))}
          </div>
        )}
        {state?.zoom && state.zoom.max > state.zoom.min && !rec && mode !== 'room' && (
          <input type="range" class="zoom" aria-label="Zoom" min={state.zoom.min} max={Math.min(state.zoom.max, 5)} step={state.zoom.step || 0.1} value={state.zoom.value}
            onInput={(e) => void cam.current?.setZoom(parseFloat((e.currentTarget as HTMLInputElement).value))} />
        )}
        <div class="shutter-row">
          {mode === 'item' && !rec ? (
            <div class="seg small">
              <button class={itemKind === 'video' ? 'on' : ''} onClick={() => setItemKind('video')}>Video</button>
              <button class={itemKind === 'photo' ? 'on' : ''} onClick={() => setItemKind('photo')}>Photo</button>
            </div>
          ) : <span class="slot" />}
          {mode === 'room'
            ? <Btn label={`Finish (${shots.current.length})`} kind="primary" disabled={shots.current.length < 4} onClick={finishScan} />
            : <button class={`shutter ${rec ? 'rec' : ''} ${mode === 'item' && itemKind === 'video' ? 'video' : ''}`} aria-label={rec ? 'Stop recording' : 'Capture'} disabled={!state} onClick={shoot}><i /></button>}
          <span class="slot">{rec ? `${(recMs / 1000).toFixed(0)}s` : ''}</span>
        </div>
      </div>
    </div>
  );
}
