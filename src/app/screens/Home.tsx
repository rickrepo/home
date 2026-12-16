import { useRef, useState } from 'preact/hooks';
import type { Artifact } from '../../core/types';
import { applyMeasuredSize, createScene } from '../pipeline';
import { deleteArtifact, deleteRoom, go, saveArtifact, saveScene, useApp, useBlobUrl, withBusy } from '../state';
import { Btn, fmt, I, LengthInput, Sheet } from '../ui';
import { ArtifactThumb } from './SceneEditor';

function SceneCard({ id }: { id: string }) {
  const scene = useApp().scenes.find((s) => s.id === id)!;
  const url = useBlobUrl(scene.thumbnail);
  return (
    <button class="scene-card" onClick={() => go({ name: 'scene', id })}>
      {url ? <img src={url} alt="" /> : <div class="ph" />}
      <div class="scene-meta"><strong>{scene.name}</strong><span>{scene.variants.length} look{scene.variants.length > 1 ? 's' : ''}</span></div>
    </button>
  );
}

function ArtifactSheet({ a, onClose }: { a: Artifact; onClose: () => void }) {
  const url = useBlobUrl(a.views[0].cutout);
  const set = (dim: 'width' | 'height' | 'depth') => (m: number) => void saveArtifact(applyMeasuredSize(a, dim, m));
  return (
    <Sheet title="Library item" onClose={onClose}>
      <div class="art-detail">
        <div class="art-img big checker">{url && <img src={url} alt="" />}</div>
        <div class="list">
          <label class="field"><span>Name</span><input value={a.name} onChange={(e) => void saveArtifact({ ...a, name: (e.currentTarget as HTMLInputElement).value || a.name })} /></label>
          <p class="muted">{a.sizeIsMeasured ? 'Using your measurement.' : 'Size is estimated from the camera — type any one real measurement to lock it in (the others follow).'}</p>
          <div class="row">
            <LengthInput label="Width" value={a.size.width} onCommit={set('width')} />
            <LengthInput label="Height" value={a.size.height} onCommit={set('height')} />
            <LengthInput label="Depth" value={a.size.depth} onCommit={set('depth')} />
          </div>
          <Btn icon={I.trash} kind="danger" label="Delete from library" onClick={() => { void deleteArtifact(a.id); onClose(); }} />
        </div>
      </div>
    </Sheet>
  );
}

export function Home() {
  const app = useApp();
  const tab = (app.route.name === 'home' && app.route.tab) || 'scenes';
  const [open, setOpen] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const photoIn = useRef<HTMLInputElement>(null);
  const itemIn = useRef<HTMLInputElement>(null);
  const openArtifact = app.artifacts.find((a) => a.id === open);

  const importScene = async (file?: File | null) => {
    if (!file) return;
    const scene = await withBusy('Understanding the room · estimating depth', () => createScene({ image: file }, `Scene ${app.scenes.length + 1}`));
    if (scene) { await saveScene(scene); go({ name: 'scene', id: scene.id }); }
  };
  const importItem = (file?: File | null) => {
    if (file) go({ name: 'import-item', source: file, kind: file.type.startsWith('video') ? 'video' : 'photo' });
  };

  return (
    <div class="screen home">
      <header class="bar">
        <h1>Restage</h1>
        <span class="grow" />
        <Btn icon={I.settings} title="Device & settings" onClick={() => go({ name: 'device' })} />
      </header>
      <div class="tabs">
        {(['scenes', 'library', 'rooms'] as const).map((t) => (
          <button class={tab === t ? 'on' : ''} onClick={() => go({ name: 'home', tab: t })}>
            {t === 'scenes' ? `Scenes (${app.scenes.length})` : t === 'library' ? `Library (${app.artifacts.length})` : `Rooms (${app.rooms.length})`}
          </button>
        ))}
      </div>

      <main class="content">
        {tab === 'scenes' && (
          app.scenes.length ? <div class="scene-grid">{app.scenes.map((s) => <SceneCard id={s.id} key={s.id} />)}</div> : (
            <div class="empty">
              <h2>See new furniture in your own room</h2>
              <ol>
                <li><b>Capture a scene</b> — one photo of your room. Depth and the floor are worked out on your phone.</li>
                <li><b>Scan furniture</b> at a store with a short video; tap the piece to lift it out cleanly.</li>
                <li><b>Drag it in</b> at true size, replace what's there, and flip between looks.</li>
              </ol>
              <p class="muted privacy-note">Private by design: photos are processed on your phone and never uploaded.</p>
            </div>
          )
        )}
        {tab === 'library' && (
          app.artifacts.length ? <div class="art-grid">{app.artifacts.map((a) => <ArtifactThumb a={a} key={a.id} onClick={() => setOpen(a.id)} />)}</div>
            : <div class="empty"><h2>No furniture yet</h2><p>Take a slow video around a piece you like. The sharpest frames are picked automatically and you tap the item to lift it.</p></div>
        )}
        {tab === 'rooms' && (
          app.rooms.length ? (
            <div class="list">
              {app.rooms.map((r) => (
                <div class="room-row" key={r.id}>
                  <button class="grow" onClick={() => go({ name: 'room', id: r.id })}>
                    <strong>{r.name}</strong>
                    <span class="muted">{fmt(r.dimensions.width)} × {fmt(r.dimensions.length)} · ceiling {fmt(r.dimensions.height)} · {(r.points.length / 3 / 1000).toFixed(0)}k points</span>
                  </button>
                  <Btn icon={I.trash} small title="Delete room" onClick={() => confirm(`Delete "${r.name}"?`) && void deleteRoom(r.id)} />
                </div>
              ))}
            </div>
          ) : <div class="empty"><h2>Build a 3D model of a room</h2><p>Walk slowly around the room filming every surface. The video is tracked and fused on your phone into a measured 3D model you can walk through.</p></div>
        )}
      </main>

      <div class="fab-row">
        <Btn icon={I.plus} label="New" kind="primary" onClick={() => setAdding(true)} />
      </div>

      {adding && (
        <Sheet title="Create" onClose={() => setAdding(false)}>
          <div class="list">
            <div class="choice"><div><strong>Room scene</strong><span class="muted">A photo of your room to redesign</span></div>
              <Btn icon={I.camera} label="Camera" kind="primary" onClick={() => go({ name: 'capture', mode: 'scene' })} />
              <Btn icon={I.image} label="Photo" onClick={() => photoIn.current?.click()} /></div>
            <div class="choice"><div><strong>Furniture</strong><span class="muted">Video or photo of a piece you like</span></div>
              <Btn icon={I.video} label="Camera" kind="primary" onClick={() => go({ name: 'capture', mode: 'item' })} />
              <Btn icon={I.image} label="File" onClick={() => itemIn.current?.click()} /></div>
            <div class="choice"><div><strong>3D room scan</strong><span class="muted">Walk-through video → 3D model</span></div>
              <Btn icon={I.scan} label="Scan" kind="primary" onClick={() => go({ name: 'capture', mode: 'room' })} /></div>
          </div>
        </Sheet>
      )}
      <input ref={photoIn} type="file" accept="image/*" hidden data-testid="scene-file" onChange={(e) => { setAdding(false); void importScene((e.currentTarget as HTMLInputElement).files?.[0]); (e.currentTarget as HTMLInputElement).value = ''; }} />
      <input ref={itemIn} type="file" accept="image/*,video/*" hidden data-testid="item-file" onChange={(e) => { setAdding(false); importItem((e.currentTarget as HTMLInputElement).files?.[0]); (e.currentTarget as HTMLInputElement).value = ''; }} />
      {openArtifact && <ArtifactSheet a={openArtifact} onClose={() => setOpen(null)} />}
    </div>
  );
}
