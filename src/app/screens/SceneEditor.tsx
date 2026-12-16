import { createPortal } from 'preact/compat';
import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { Artifact, Placement, ReferenceMeasurement, Scene, Variant, Vec3 } from '../../core/types';
import { uid } from '../../core/units';
import { algo } from '../algo';
import { calibrateFrame, frameRuntime, liftSelection, removeSelection } from '../pipeline';
import { Stage } from '../stage';
import { deleteScene, go, saveArtifact, saveScene, toast, useApp, useBlobUrl, withBusy } from '../state';
import { Btn, fmt, fmtSize, I, LengthInput, MaskOverlay, Sheet, usePicker } from '../ui';

type Tool = 'arrange' | 'pick' | 'measure';

const cloneVariant = (v: Variant): Variant => ({ ...v, removals: [...v.removals], placements: v.placements.map((p) => ({ ...p, position: [...p.position] as Vec3 })) });

export function ArtifactThumb({ a, onClick, selected }: { a: Artifact; onClick?: () => void; selected?: boolean }) {
  const url = useBlobUrl(a.views[0]?.cutout);
  return (
    <button class={`art-card ${selected ? 'selected' : ''}`} onClick={onClick}>
      <div class="art-img checker">{url && <img src={url} alt="" />}</div>
      <div class="art-name">{a.name}</div>
      <div class="art-dim">{fmt(a.size.width)} × {fmt(a.size.height)}{a.sizeIsMeasured ? '' : ' ≈'}</div>
    </button>
  );
}

export function SceneEditor({ id }: { id: string }) {
  const app = useApp();
  const scene = app.scenes.find((s) => s.id === id);
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const [stageReady, setStageReady] = useState(false);
  const [tool, setTool] = useState<Tool>('arrange');
  const [mode, setMode] = useState<'photo' | 'orbit'>('photo');
  const [selected, setSelected] = useState<string | null>(null);
  const [sheet, setSheet] = useState<null | 'library' | 'replace' | 'menu'>(null);
  const [addNeg, setAddNeg] = useState(false);
  const [, bump] = useState(0);
  const history = useRef<Variant[]>([]);
  const replaceAt = useRef<{ position: Vec3; width: number } | null>(null);
  const [measure, setMeasure] = useState<{ pts: [number, number][]; dist: number | null }>({ pts: [], dist: null });

  const variant = scene ? scene.variants[Math.min(scene.activeVariant, scene.variants.length - 1)] : null;
  const picker = usePicker(scene?.frame ?? null, tool === 'pick' && stageReady);

  // stage lifecycle
  useEffect(() => {
    if (!scene || !hostRef.current) return;
    const stage = new Stage(hostRef.current);
    stageRef.current = stage;
    stage.onSelect = setSelected;
    stage.onPlacementChange = (_p, done) => { if (done) void saveScene(scene); bump((n) => n + 1); };
    let live = true;
    withBusy('Opening scene', () => stage.setScene(scene, app.artifacts)).then(() => live && setStageReady(true));
    return () => { live = false; stage.dispose(); stageRef.current = null; setStageReady(false); };
  }, [id]);

  useEffect(() => { stageRef.current?.setArtifacts(app.artifacts); }, [app.artifacts]);
  useEffect(() => {
    const st = stageRef.current;
    if (!st) return;
    st.interactive = tool === 'arrange';
    if (tool !== 'arrange') { st.select(null); if (mode !== 'photo') { setMode('photo'); st.setMode('photo'); } }
    setMeasure({ pts: [], dist: null });
  }, [tool]);

  if (!scene || !variant) return <div class="screen center"><p>Scene not found.</p><Btn label="Back" onClick={() => go({ name: 'home' })} /></div>;
  const stage = stageRef.current;
  const frame = scene.frame;
  const placement = variant.placements.find((p) => p.id === selected) ?? null;
  const selArtifact = placement ? app.artifacts.find((a) => a.id === placement.artifactId) : null;

  const pushHistory = () => { history.current.push(cloneVariant(variant)); if (history.current.length > 30) history.current.shift(); };
  const commit = async () => { await stage?.setVariant(variant); void saveScene(scene); bump((n) => n + 1); };
  const undo = () => {
    const prev = history.current.pop();
    if (!prev) return;
    scene.variants[scene.activeVariant] = prev;
    void stage?.setVariant(prev).then(() => { void saveScene(scene); bump((n) => n + 1); });
  };

  const switchVariant = (i: number) => {
    scene.activeVariant = i;
    history.current = [];
    stage?.select(null);
    void stage?.setVariant(scene.variants[i]);
    void saveScene(scene);
    bump((n) => n + 1);
  };
  const addVariant = () => {
    const v = cloneVariant(variant);
    v.id = uid();
    v.placements.forEach((p) => (p.id = uid()));
    v.name = `Look ${scene.variants.length + 1}`;
    scene.variants.push(v);
    switchVariant(scene.variants.length - 1);
    toast(`${v.name} created from ${variant.name}`);
  };
  const deleteVariant = () => {
    if (scene.variants.length < 2) return;
    scene.variants.splice(scene.activeVariant, 1);
    switchVariant(Math.max(0, scene.activeVariant - 1));
  };

  const place = (a: Artifact, at?: Vec3, fitWidth?: number) => {
    pushHistory();
    const p: Placement = {
      id: uid(), artifactId: a.id, viewIndex: 0, position: at ?? stage?.defaultSpot() ?? [0, 0, -2.5], yaw: 0, scale: 1, flipped: false,
      matchLighting: a.source === 'store',
    };
    variant.placements.push(p);
    void commit().then(() => stage?.select(p.id));
    return p;
  };

  /* ---------------- pick tool actions ---------------- */
  const doLift = async (alsoRemove: boolean, thenPlace: boolean) => {
    if (!picker.mask) return;
    const mask = picker.mask;
    await withBusy(alsoRemove ? 'Lifting object & rebuilding background' : 'Lifting object', async () => {
      const lifted = await liftSelection(frame, mask, { hq: app.hqMatte, source: 'room', references: scene.references, name: `Object ${app.artifacts.length + 1}` });
      await saveArtifact(lifted.artifact);
      stage?.setArtifacts([lifted.artifact, ...app.artifacts]);
      pushHistory();
      if (alsoRemove) variant.removals.push(await removeSelection(frame, mask, lifted));
      if (thenPlace) {
        const p: Placement = { id: uid(), artifactId: lifted.artifact.id, viewIndex: 0, position: lifted.out.position, yaw: 0, scale: 1, flipped: false, matchLighting: false };
        variant.placements.push(p);
        await commit();
        setTool('arrange');
        stage?.select(p.id);
        toast('Lifted — drag it anywhere on the floor');
      } else {
        await commit();
        picker.reset();
        toast(`Saved to library · ${fmtSize(lifted.artifact.size)}`);
      }
    });
  };
  const doRemove = async (thenReplace: boolean) => {
    if (!picker.mask) return;
    const mask = picker.mask;
    await withBusy('Removing object & rebuilding background', async () => {
      let lifted;
      if (thenReplace) lifted = await liftSelection(frame, mask, { source: 'room', references: scene.references });
      pushHistory();
      const removal = await removeSelection(frame, mask, lifted);
      variant.removals.push(removal);
      await commit();
      picker.reset();
      if (thenReplace && lifted) {
        replaceAt.current = { position: lifted.out.position, width: lifted.out.size.width };
        setSheet('replace');
      } else setTool('arrange');
    });
  };

  /* ---------------- measure tool ---------------- */
  const onMeasureTap = async (u: number, v: number) => {
    const pts = measure.pts.length >= 2 ? [[u, v] as [number, number]] : [...measure.pts, [u, v] as [number, number]];
    setMeasure({ pts, dist: null });
    if (pts.length === 2) {
      const rt = await frameRuntime(frame);
      if (rt.metric) setMeasure({ pts, dist: await algo.measure(pts[0], pts[1], rt.metric, frame.intrinsics) });
    }
  };
  const recalibrate = async (refs: ReferenceMeasurement[], cameraHeight?: number) => {
    await withBusy('Re-solving scale', async () => {
      const oldH = frame.calibration!.cameraHeight;
      scene.references = refs;
      const c = await calibrateFrame(frame, refs, cameraHeight);
      const f = c.cameraHeight / oldH;
      // keep everything where it appears in the photo: floor positions scale with camera height
      for (const v of scene.variants) {
        for (const p of v.placements) p.position = [p.position[0] * f, p.position[1] * f, p.position[2] * f];
        for (const r of v.removals) {
          for (let i = 0; i < r.depth.data.length; i++) r.depth.data[i] *= f;
          if (r.footprint) r.footprint.position = r.footprint.position.map((x) => x * f) as Vec3;
        }
      }
      await stage?.setScene(scene, app.artifacts);
      void saveScene(scene);
      setMeasure({ pts: [], dist: null });
      toast(`Scale updated · camera was ${fmt(c.cameraHeight)} above the floor`);
    });
  };

  const onOverlayTap = (e: PointerEvent) => {
    const uv = stage?.clientToImage(e.clientX, e.clientY);
    if (!uv) return;
    if (tool === 'pick') { if (picker.ready && !picker.working) picker.tap(uv[0], uv[1], addNeg && picker.points.length ? 0 : 1); }
    else if (tool === 'measure') void onMeasureTap(uv[0], uv[1]);
  };

  const share = async () => {
    const blob = await withBusy('Rendering', () => stage!.snapshot());
    if (!blob) return;
    const file = new File([blob], `${scene.name} - ${variant.name}.jpg`, { type: 'image/jpeg' });
    try {
      if (navigator.canShare?.({ files: [file] })) { await navigator.share({ files: [file], title: scene.name }); return; }
    } catch { /* user cancelled */ }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = file.name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };

  const upd = (fn: (p: Placement) => void, record = true) => {
    if (!placement) return;
    if (record) pushHistory();
    fn(placement);
    stage?.refreshPlacement(placement.id);
    void saveScene(scene);
    bump((n) => n + 1);
  };

  const calib = frame.calibration;
  const overlay = stage && tool !== 'arrange'
    ? createPortal(
        <div class="tool-layer" onPointerDown={onOverlayTap}>
          {tool === 'pick' && <MaskOverlay picker={picker} width={frame.width} height={frame.height} />}
          {tool === 'measure' && (
            <svg viewBox={`0 0 ${frame.width} ${frame.height}`} class="measure-svg">
              {scene.references.map((r) => <line x1={r.p0[0]} y1={r.p0[1]} x2={r.p1[0]} y2={r.p1[1]} class="ref-line" vector-effect="non-scaling-stroke" />)}
              {measure.pts.length === 2 && <line x1={measure.pts[0][0]} y1={measure.pts[0][1]} x2={measure.pts[1][0]} y2={measure.pts[1][1]} class="m-line" vector-effect="non-scaling-stroke" />}
              {measure.pts.map((p) => <circle cx={p[0]} cy={p[1]} r={frame.width / 110} class="m-dot" />)}
            </svg>
          )}
        </div>, stage.overlay)
    : null;

  return (
    <div class="screen editor">
      <header class="bar">
        <Btn icon={I.back} title="Back" onClick={() => go({ name: 'home' })} />
        <input class="title-input" value={scene.name} onChange={(e) => { scene.name = (e.currentTarget as HTMLInputElement).value || 'Scene'; void saveScene(scene); }} />
        <div class="seg">
          <button class={mode === 'photo' ? 'on' : ''} onClick={() => { setMode('photo'); stage?.setMode('photo'); }}>Photo</button>
          <button class={mode === 'orbit' ? 'on' : ''} onClick={() => { setTool('arrange'); setMode('orbit'); stage?.setMode('orbit'); }}>3D</button>
        </div>
        <button class="btn plain icon-only" title="Hold to see the original photo" aria-label="Hold to compare with original"
          onPointerDown={() => stage?.setShowOriginal(true)} onPointerUp={() => stage?.setShowOriginal(false)} onPointerLeave={() => stage?.setShowOriginal(false)}>
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d={I.eye} /></svg>
        </button>
        <Btn icon={I.undo} title="Undo" onClick={undo} disabled={!history.current.length} />
        <Btn icon={I.share} title="Share image" onClick={share} />
        <Btn icon={I.settings} title="Scene options" onClick={() => setSheet('menu')} />
      </header>

      <div class="viewport" ref={hostRef} />
      {overlay}

      <div class="variants">
        {scene.variants.map((v, i) => (
          <button class={`chip ${i === scene.activeVariant ? 'on' : ''}`} onClick={() => switchVariant(i)}>{v.name}</button>
        ))}
        <button class="chip add" onClick={addVariant} title="New look from this one">＋ Look</button>
      </div>

      {tool === 'arrange' && placement && selArtifact && (
        <div class="panel">
          <div class="panel-title">
            <strong>{selArtifact.name}</strong>
            <span class="muted">{fmtSize({ width: selArtifact.size.width * placement.scale, height: selArtifact.size.height * placement.scale, depth: selArtifact.size.depth * placement.scale })}
              {placement.scale !== 1 ? ` · ${Math.round(placement.scale * 100)}% of true size` : ' · true size'}</span>
          </div>
          <div class="row scroll">
            <Btn icon={I.flip} label="Flip" small onClick={() => upd((p) => (p.flipped = !p.flipped))} />
            <Btn label="−" small title="Smaller" onClick={() => upd((p) => (p.scale = Math.max(0.25, p.scale / 1.05)))} />
            <Btn label="＋" small title="Bigger" onClick={() => upd((p) => (p.scale = Math.min(4, p.scale * 1.05)))} />
            <Btn label="1:1" small title="Reset to true size" disabled={placement.scale === 1 && placement.yaw === 0} onClick={() => upd((p) => { p.scale = 1; p.yaw = 0; })} />
            <Btn icon={I.up} label={placement.position[1] > 0.01 ? fmt(placement.position[1]) : 'Raise'} small title="Raise off the floor (shelves, wall art)" onClick={() => upd((p) => (p.position = [p.position[0], p.position[1] > 1.6 ? 0 : p.position[1] + 0.2, p.position[2]]))} />
            <Btn icon={I.sun} label="Light" small active={placement.matchLighting} title="Match the room's lighting" onClick={() => upd((p) => (p.matchLighting = !p.matchLighting))} />
            <Btn icon={I.copy} label="Copy" small onClick={() => { pushHistory(); const c: Placement = { ...placement, id: uid(), position: [placement.position[0] + 0.4, placement.position[1], placement.position[2]] }; variant.placements.push(c); void commit().then(() => stage?.select(c.id)); }} />
            <Btn icon={I.trash} label="Delete" small kind="danger" onClick={() => { pushHistory(); variant.placements = variant.placements.filter((p) => p.id !== placement.id); void commit(); }} />
          </div>
        </div>
      )}

      {tool === 'pick' && (
        <div class="panel">
          <div class="panel-title">
            <strong>{!picker.ready ? 'Analysing photo…' : picker.working ? 'Selecting…' : picker.mask ? 'Selected' : 'Tap an object in the photo'}</strong>
            {picker.mask && <span class="muted">Tap again to add parts{addNeg ? ' — now removing' : ''}</span>}
          </div>
          {picker.points.length > 0 && (
            <div class="row scroll">
              <div class="seg small">
                <button class={!addNeg ? 'on' : ''} onClick={() => setAddNeg(false)}>＋ Add</button>
                <button class={addNeg ? 'on' : ''} onClick={() => setAddNeg(true)}>− Cut</button>
              </div>
              <Btn label="Less" small title="Select a smaller part" disabled={!picker.mask} onClick={() => picker.resize(-1)} />
              <Btn label="More" small title="Select the whole object / group" disabled={!picker.mask} onClick={() => picker.resize(1)} />
              <Btn icon={I.undo} small title="Undo tap" onClick={picker.undo} />
              <Btn icon={I.move} label="Move" small kind="primary" disabled={!picker.mask} title="Lift it out so you can drag it around" onClick={() => doLift(true, true)} />
              <Btn icon={I.swap} label="Replace" small disabled={!picker.mask} title="Remove it and put a library item in its place" onClick={() => doRemove(true)} />
              <Btn icon={I.trash} label="Remove" small disabled={!picker.mask} onClick={() => doRemove(false)} />
              <Btn icon={I.copy} label="Save copy" small disabled={!picker.mask} title="Add to your library without changing the photo" onClick={() => doLift(false, false)} />
            </div>
          )}
        </div>
      )}

      {tool === 'measure' && calib && (
        <div class="panel">
          <div class="panel-title">
            <strong>{measure.dist != null ? `≈ ${fmt(measure.dist)}` : measure.pts.length === 1 ? 'Tap the other end' : 'Tap two points to measure'}</strong>
            <span class="muted">Scale: {calib.scaleSource === 'reference-measurement' ? `${scene.references.length} of your measurements` : calib.scaleSource === 'user-height' ? 'your camera height' : 'assumed camera height'} · floor fit {Math.round(calib.floorConfidence * 100)}%</span>
          </div>
          <div class="row scroll">
            {measure.pts.length === 2 && measure.dist != null && (
              <LengthInput label="It's really" value={null} onCommit={(m) => recalibrate([...scene.references, { p0: measure.pts[0], p1: measure.pts[1], length: m }])} />
            )}
            <LengthInput label="Camera height" value={calib.cameraHeight} onCommit={(m) => recalibrate([], m)} />
            {scene.references.length > 0 && <Btn label="Clear my measurements" small onClick={() => recalibrate([])} />}
          </div>
        </div>
      )}

      <nav class="toolbar">
        <Btn icon={I.move} label="Arrange" active={tool === 'arrange'} onClick={() => setTool('arrange')} />
        <Btn icon={I.wand} label="Select" active={tool === 'pick'} onClick={() => setTool('pick')} />
        <Btn icon={I.sofa} label="Add" onClick={() => { setTool('arrange'); replaceAt.current = null; setSheet('library'); }} />
        <Btn icon={I.ruler} label="Measure" active={tool === 'measure'} onClick={() => setTool('measure')} />
      </nav>

      {(sheet === 'library' || sheet === 'replace') && (
        <Sheet title={sheet === 'replace' ? 'Replace with…' : 'Add from your library'} onClose={() => { setSheet(null); setTool('arrange'); }}>
          {app.artifacts.length === 0 && <p class="muted pad">Your library is empty. Scan furniture at a store (Home → Add furniture), or use Select → Save copy on anything in a photo.</p>}
          <div class="art-grid">
            {app.artifacts.map((a) => (
              <ArtifactThumb a={a} onClick={() => { setSheet(null); setTool('arrange'); place(a, sheet === 'replace' ? replaceAt.current?.position : undefined); }} />
            ))}
          </div>
          <div class="row pad">
            <Btn icon={I.video} label="Scan furniture" onClick={() => go({ name: 'capture', mode: 'item' })} />
          </div>
        </Sheet>
      )}
      {sheet === 'menu' && (
        <Sheet title="Scene" onClose={() => setSheet(null)}>
          <div class="list">
            <label class="field"><span>Look name</span>
              <input value={variant.name} onChange={(e) => { variant.name = (e.currentTarget as HTMLInputElement).value || variant.name; void saveScene(scene); bump((n) => n + 1); }} /></label>
            <Btn icon={I.trash} label={`Delete look "${variant.name}"`} disabled={scene.variants.length < 2} onClick={() => { deleteVariant(); setSheet(null); }} />
            <Btn icon={I.trash} kind="danger" label="Delete scene" onClick={() => { if (confirm(`Delete "${scene.name}"?`)) { void deleteScene(scene.id); go({ name: 'home' }); } }} />
            <p class="muted">Depth: {frame.rawDepth?.width}×{frame.rawDepth?.height} · camera {calib ? fmt(calib.cameraHeight) : '—'} high, tilted {calib ? Math.round((Math.asin(Math.max(-1, Math.min(1, -calib.upCam[2]))) * 180) / Math.PI) : 0}° down{frame.sensorUpCam ? ' (from motion sensors)' : ' (estimated from the floor)'}.</p>
          </div>
        </Sheet>
      )}
    </div>
  );
}
