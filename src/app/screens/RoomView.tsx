import { useEffect, useRef, useState } from 'preact/hooks';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Frame, RoomModel, Scene } from '../../core/types';
import { uid } from '../../core/units';
import { db } from '../db';
import { canvasToBlob, decode, drawToCanvas, fitSize } from '../img';
import { go, saveRoom, saveScene, toast, useApp, useBlobUrl, withBusy } from '../state';
import { Btn, fmt, I, LengthInput } from '../ui';

function FrameThumb({ frame, onClick }: { frame: Frame; onClick: () => void }) {
  const url = useBlobUrl(frame.image);
  return <button class="key" onClick={onClick} title="Open this view as a scene">{url && <img src={url} alt="" />}</button>;
}

/** Rescales a whole room about the scan origin on the floor. */
function scaleRoom(r: RoomModel, f: number): RoomModel {
  const points = new Float32Array(r.points.length);
  for (let i = 0; i < points.length; i++) points[i] = r.points[i] * f;
  return {
    ...r, points, floorPolygon: r.floorPolygon.map(([x, z]) => [x * f, z * f] as [number, number]), ceilingHeight: r.ceilingHeight * f,
    dimensions: { width: r.dimensions.width * f, length: r.dimensions.length * f, height: r.dimensions.height * f },
  };
}

export function RoomView({ id }: { id: string }) {
  const app = useApp();
  const room = app.rooms.find((r) => r.id === id);
  const host = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(false);
  const [frames, setFrames] = useState<Frame[]>([]);
  const api = useRef<{ setTop(t: boolean): void } | null>(null);

  useEffect(() => {
    if (!room) return;
    let live = true;
    Promise.all(room.frameIds.map((fid) => db.get<Frame>('kv', `frame:${fid}`))).then((fs) => live && setFrames(fs.filter((f): f is Frame => !!f)));
    return () => { live = false; };
  }, [room?.id]);

  useEffect(() => {
    if (!room || !host.current) return;
    const el = host.current;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x0b0d10);
    el.append(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 200);
    const controls = new OrbitControls(camera, renderer.domElement);
    const span = Math.max(room.dimensions.width, room.dimensions.length, 2);

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(room.points, 3));
    g.setAttribute('color', new THREE.BufferAttribute(room.colors, 3, true));
    const cloud = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.035, vertexColors: true, sizeAttenuation: true }));
    scene.add(cloud);

    const poly = room.floorPolygon;
    if (poly.length > 2) {
      const mk = (y: number, color: number) => new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(poly.map(([x, z]) => new THREE.Vector3(x, y, z))), new THREE.LineBasicMaterial({ color }));
      scene.add(mk(0.01, 0x38bdf8), mk(room.ceilingHeight, 0x64748b));
      const pts: THREE.Vector3[] = [];
      for (const [x, z] of poly) pts.push(new THREE.Vector3(x, 0, z), new THREE.Vector3(x, room.ceilingHeight, z));
      scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x64748b })));
    }
    const grid = new THREE.GridHelper(Math.ceil(span * 2), Math.ceil(span * 2), 0x334155, 0x1e293b);
    scene.add(grid);

    let raf = 0;
    const render = () => { raf = 0; renderer.render(scene, camera); };
    const req = () => { if (!raf) raf = requestAnimationFrame(render); };
    controls.addEventListener('change', req);
    const setView = (t: boolean) => {
      if (t) { camera.position.set(0, span * 1.6, 0.001); controls.target.set(0, 0, 0); cloud.material.size = 0.05; }
      else { camera.position.set(span * 0.9, room.ceilingHeight * 1.6 + span * 0.5, span * 0.9); controls.target.set(0, room.ceilingHeight * 0.4, 0); cloud.material.size = 0.035; }
      controls.update(); req();
    };
    api.current = { setTop: setView };
    setView(false);
    const ro = new ResizeObserver(() => {
      renderer.setSize(el.clientWidth, el.clientHeight);
      camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
      camera.updateProjectionMatrix(); req();
    });
    ro.observe(el);
    return () => { ro.disconnect(); cancelAnimationFrame(raf); controls.dispose(); g.dispose(); renderer.dispose(); renderer.domElement.remove(); };
  }, [room]);

  if (!room) return <div class="screen center"><p>Room not found.</p><Btn label="Back" onClick={() => go({ name: 'home', tab: 'rooms' })} /></div>;

  const openAsScene = async (frame: Frame) => {
    const scene = await withBusy('Opening view', async () => {
      const bmp = await decode(frame.image);
      const t = fitSize(frame.width, frame.height, 480);
      const thumbnail = await canvasToBlob(drawToCanvas(bmp, t.width, t.height), 'image/jpeg', 0.8);
      bmp.close();
      const now = Date.now();
      const s: Scene = {
        id: uid(), name: `${room.name} view`, roomId: room.id, frame: { ...frame, id: uid() }, references: [], thumbnail, createdAt: now, updatedAt: now, activeVariant: 0,
        variants: [{ id: uid(), name: 'Look 1', removals: [], placements: [] }],
      };
      return s;
    });
    if (scene) { await saveScene(scene); go({ name: 'scene', id: scene.id }); }
  };

  return (
    <div class="screen room">
      <header class="bar">
        <Btn icon={I.back} title="Back" onClick={() => go({ name: 'home', tab: 'rooms' })} />
        <input class="title-input" value={room.name} onChange={(e) => void saveRoom({ ...room, name: (e.currentTarget as HTMLInputElement).value || room.name })} />
        <div class="seg">
          <button class={!top ? 'on' : ''} onClick={() => { setTop(false); api.current?.setTop(false); }}>3D</button>
          <button class={top ? 'on' : ''} onClick={() => { setTop(true); api.current?.setTop(true); }}>Plan</button>
        </div>
      </header>
      <div class="viewport" ref={host} />
      {frames.length > 0 && <div class="keys">{frames.map((f) => <FrameThumb frame={f} onClick={() => void openAsScene(f)} />)}</div>}
      <div class="panel">
        <div class="panel-title">
          <strong>{fmt(room.dimensions.width)} × {fmt(room.dimensions.length)}</strong>
          <span class="muted">ceiling {fmt(room.ceilingHeight)} · {(room.points.length / 3000).toFixed(0)}k points · tap a view above to design in it</span>
        </div>
        <div class="row">
          <LengthInput label="Real ceiling height" value={room.ceilingHeight} onCommit={(m) => { void saveRoom(scaleRoom(room, m / room.ceilingHeight)); toast('Room rescaled to your measurement'); }} />
          <LengthInput label="Real width" value={room.dimensions.width} onCommit={(m) => { void saveRoom(scaleRoom(room, m / room.dimensions.width)); toast('Room rescaled to your measurement'); }} />
        </div>
      </div>
    </div>
  );
}
