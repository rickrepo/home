import { useEffect, useRef, useState } from 'preact/hooks';
import { CameraSession, MotionSensor, keepAwake, type CameraState } from '../../capture';
import type { Intrinsics } from '../../core/types';
import { defaultIntrinsics } from '../../geometry';
import { processWalk, resetWalkWorkers } from '../../walk/pipeline';
import { MAX_KEYFRAMES, WalkRecorder, type WalkStatus } from '../../walk/recorder';
import { db } from '../db';
import { getState, go, saveRoom, setBusy, toast } from '../state';
import { Btn, I, LengthInput } from '../ui';

const HINTS: Record<WalkStatus['hint'], string> = {
  ok: 'Good — keep moving slowly',
  'slow-down': 'Slow down',
  lost: 'Lost track — point back at something you already filmed',
  'low-texture': 'Too plain — include furniture, edges or the floor',
  full: 'Scan is full — tap Finish',
};
const YAW_BINS = 36;

/** Walk-through room scan: continuous video → live tracking → fused 3D model, all on the device. */
export function WalkCapture() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const ringRef = useRef<HTMLCanvasElement>(null);
  const cam = useRef<CameraSession | null>(null);
  const motion = useRef<MotionSensor | null>(null);
  const recorder = useRef<WalkRecorder | null>(null);
  const t0 = useRef(0);
  const seen = useRef(new Uint8Array(YAW_BINS));
  const [state, setState] = useState<CameraState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [needMotionTap, setNeedMotionTap] = useState(false);
  const [phase, setPhase] = useState<'ready' | 'recording' | 'processing'>('ready');
  const [status, setStatus] = useState<WalkStatus | null>(null);
  const [height, setHeight] = useState<number | undefined>(undefined);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  const startMotion = async () => {
    const ok = await (motion.current ??= new MotionSensor()).start();
    setNeedMotionTap(false);
    if (!ok) toast('Motion sensors unavailable — the scan still works, a little less reliably.');
  };

  useEffect(() => {
    let live = true;
    let release: (() => void) | null = null;
    const video = videoRef.current!;
    const session = new CameraSession(video);
    cam.current = session;
    session.onStateChange = (s) => live && setState({ ...s });
    session.start({ preferResolution: '1080p', audio: false })
      .then((s) => live && setState(s))
      .catch((e) => live && setError(e?.message ?? 'Camera unavailable'));
    void keepAwake().then((r) => (live ? (release = r) : r()));
    void (motion.current = new MotionSensor()).start().then((ok) => { if (live && !ok && MotionSensor.needsPermission()) setNeedMotionTap(true); });

    // Frame pump: the newest camera frame goes to the recorder ~10×/s; anything arriving while it is busy is skipped.
    let handle = 0, lastOffer = 0;
    const hasRvfc = 'requestVideoFrameCallback' in video;
    const schedule = () => { handle = hasRvfc ? (video as any).requestVideoFrameCallback(pump) : requestAnimationFrame(pump); };
    const pump = () => {
      if (!live) return;
      schedule();
      const rec = recorder.current;
      const now = performance.now();
      if (phaseRef.current !== 'recording' || !rec || rec.isBusy || now - lastOffer < 95 || !video.videoWidth) return;
      lastOffer = now;
      const w = video.videoWidth, h = video.videoHeight;
      let k: Intrinsics;
      try { k = session.intrinsicsFor(w, h); } catch { k = defaultIntrinsics(w, h); }
      const a = motion.current?.latest;
      if (a) {
        const yaw = Math.atan2(a.rotation[2], a.rotation[8]);
        seen.current[((Math.round((yaw / (2 * Math.PI)) * YAW_BINS) % YAW_BINS) + YAW_BINS) % YAW_BINS] = 1;
      }
      void rec.offer(video, w, h, (now - t0.current) / 1000, k, a?.rotation, a?.angularSpeed ?? 0).then((s) => { if (live) { setStatus({ ...s }); drawRing(); } }).catch((e) => { console.error(e); });
    };
    schedule();
    return () => {
      live = false;
      if (hasRvfc) (video as any).cancelVideoFrameCallback?.(handle); else cancelAnimationFrame(handle);
      session.stop(); motion.current?.stop(); release?.();
      if (phaseRef.current !== 'processing') resetWalkWorkers();
    };
  }, []);

  const drawRing = () => {
    const c = ringRef.current;
    if (!c) return;
    const ctx = c.getContext('2d')!, r = c.width / 2;
    ctx.clearRect(0, 0, c.width, c.height);
    for (let i = 0; i < YAW_BINS; i++) {
      const a0 = (i - 0.5) / YAW_BINS * 2 * Math.PI - Math.PI / 2, a1 = (i + 0.5) / YAW_BINS * 2 * Math.PI - Math.PI / 2;
      ctx.beginPath(); ctx.arc(r, r, r - 5, a0 + 0.02, a1 - 0.02);
      ctx.lineWidth = 6; ctx.strokeStyle = seen.current[i] ? '#38bdf8' : 'rgba(255,255,255,.22)'; ctx.stroke();
    }
    const a = motion.current?.latest;
    if (a) {
      const yaw = Math.atan2(a.rotation[2], a.rotation[8]) - Math.PI / 2;
      ctx.beginPath(); ctx.arc(r + Math.cos(yaw) * (r - 5), r + Math.sin(yaw) * (r - 5), 5, 0, 2 * Math.PI); ctx.fillStyle = '#fff'; ctx.fill();
    }
  };

  const start = async () => {
    try {
      seen.current.fill(0);
      const rec = new WalkRecorder();
      await rec.begin();
      recorder.current = rec;
      t0.current = performance.now();
      setStatus(null);
      setPhase('recording');
    } catch (e) { toast(e instanceof Error ? e.message : String(e), 'error'); }
  };

  const finish = async () => {
    const rec = recorder.current;
    if (!rec) return;
    setPhase('processing');
    setBusy('Finishing the recording', 0);
    try {
      const recording = await rec.finish();
      cam.current?.stop();
      const { room, frames } = await processWalk(recording, `Room ${getState().rooms.length + 1}`, (p) => setBusy(p.label, p.progress), { cameraHeight: height });
      for (const f of frames) await db.put('kv', `frame:${f.id}`, f);
      await saveRoom(room);
      setBusy(null);
      go({ name: 'room', id: room.id });
    } catch (e) {
      console.error(e);
      setBusy(null);
      resetWalkWorkers();
      toast(e instanceof Error ? e.message : String(e), 'error');
      go({ name: 'home', tab: 'rooms' });
    }
  };

  // Test hook: lets an automated run feed a recorded sequence through exactly the same recorder and pipeline.
  useEffect(() => {
    (window as any).__walk = {
      start,
      offer: async (blob: Blob, time: number, k: Intrinsics, rotation?: number[]) => {
        const bmp = await createImageBitmap(blob);
        const s = await recorder.current!.offer(bmp, bmp.width, bmp.height, time, k, rotation, 0);
        bmp.close(); setStatus({ ...s });
        return s;
      },
      finish,
    };
    return () => { delete (window as any).__walk; };
  });

  const secs = status ? Math.floor(status.time) : 0;
  const coverage = seen.current.reduce((a, b) => a + b, 0) / YAW_BINS;
  return (
    <div class="screen capture">
      <video ref={videoRef} playsInline muted autoPlay class="cam" />
      <header class="bar overlay-bar">
        <Btn icon={I.back} title="Back" onClick={() => go({ name: 'home', tab: 'rooms' })} />
        <span class="pill">Room scan{state ? ` · ${state.width}×${state.height}` : ''}</span>
        <span class="grow" />
        {state?.torchAvailable && <Btn icon={I.bolt} title="Light" active={!!state.torch} onClick={() => void cam.current?.setTorch(!state.torch)} />}
      </header>

      {error && <div class="cam-error"><p>{error}</p><Btn label="Back" onClick={() => go({ name: 'home' })} /></div>}
      {needMotionTap && !error && <button class="pill cta" onClick={() => void startMotion()}>Tap to enable motion sensors — steadier scan</button>}

      {phase === 'recording' && (
        <div class="walk-hud">
          <canvas ref={ringRef} width={96} height={96} class="walk-ring" />
          <div class="walk-stats">
            <strong>{Math.floor(secs / 60)}:{String(secs % 60).padStart(2, '0')}</strong>
            <span>{status?.keyframes ?? 0}/{MAX_KEYFRAMES} views</span>
            <div class="walk-health"><i style={{ width: `${Math.round((status?.health ?? 1) * 100)}%`, background: (status?.health ?? 1) > 0.5 ? '#4ade80' : (status?.health ?? 1) > 0.25 ? '#facc15' : '#f87171' }} /></div>
          </div>
        </div>
      )}

      {phase === 'ready' && !error && (
        <div class="walk-intro">
          <h2>Walk the room</h2>
          <ol>
            <li>Hold the phone upright at chest height and press start.</li>
            <li><b>Walk slowly</b> around the room, pointing at walls and furniture as if spray-painting every surface. Step sideways — don't just spin on the spot.</li>
            <li>Keep some floor in view, go around furniture, and end where you began. 1–3 minutes is plenty for one room.</li>
          </ol>
          <LengthInput label="Phone height above floor (optional, sets true scale)" value={height ?? null} placeholder="e.g. 1.4 m" onCommit={(m) => setHeight(m)} />
        </div>
      )}

      <div class="cam-bottom">
        {phase === 'recording' && <div class={`tip ${status && status.hint !== 'ok' ? 'warn' : ''}`}>{status ? HINTS[status.hint] : 'Starting…'}{coverage > 0 ? ` · ${Math.round(coverage * 100)}% of directions seen` : ''}</div>}
        <div class="shutter-row">
          <span class="slot" />
          {phase === 'ready'
            ? <button class="shutter video" aria-label="Start scan" disabled={!state} onClick={() => void start()}><i /></button>
            : <Btn label={`Finish (${status?.keyframes ?? 0})`} kind="primary" disabled={phase !== 'recording' || (status?.keyframes ?? 0) < 8} onClick={() => void finish()} />}
          <span class="slot" />
        </div>
      </div>
    </div>
  );
}
