import { useEffect, useRef, useState } from 'preact/hooks';
import type { Artifact, Frame, Vec3 } from '../../core/types';
import { extractVideoFrames, grabVideoFrameAt } from '../../capture';
import { algo } from '../algo';
import { canvasToBlob, drawToCanvas, toRgba } from '../img';
import { applyMeasuredSize, calibrateFrame, createFrame, liftSelection } from '../pipeline';
import { go, saveArtifact, setBusy, toast, useApp, useBlobUrl, withBusy } from '../state';
import { Btn, I, LengthInput, MaskOverlay, usePicker } from '../ui';

interface Key { time: number; thumb: Blob; sharpness: number }

function Thumb({ k, on, onClick }: { k: Key; on: boolean; onClick: () => void }) {
  const url = useBlobUrl(k.thumb);
  return <button class={`key ${on ? 'on' : ''}`} onClick={onClick}>{url && <img src={url} alt="" />}</button>;
}

/** Store flow: video/photo → sharpest frames → tap the piece → clean cut-out with real dimensions → library. */
export function ImportItem({ source, kind, upCam }: { source: Blob; kind: 'video' | 'photo'; upCam?: Vec3 }) {
  const app = useApp();
  const [keys, setKeys] = useState<Key[]>([]);
  const [current, setCurrent] = useState(-1);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [addNeg, setAddNeg] = useState(false);
  const [result, setResult] = useState<Artifact | null>(null);
  const imgUrl = useBlobUrl(frame?.image);
  const cutUrl = useBlobUrl(result?.views[0].cutout);
  const picker = usePicker(frame, !!frame && !result);
  const boxRef = useRef<HTMLDivElement>(null);

  const loadFrame = async (image: Blob | ImageBitmap, up?: Vec3) => {
    const f = await withBusy('Estimating depth', async () => {
      const fr = await createFrame({ image, upCam: up });
      await calibrateFrame(fr);
      return fr;
    });
    if (f) { setFrame(f); setResult(null); }
  };

  useEffect(() => {
    let live = true;
    if (kind === 'photo') { void loadFrame(source, upCam); return; }
    (async () => {
      setBusy('Reading video', 0);
      try {
        const found: (Key & { signature: Float32Array })[] = [];
        await extractVideoFrames(source, {
          fps: 3, maxFrames: 60, maxSize: 512,
          onFrame: async ({ bitmap, time, index, total }) => {
            const q = await algo.frameQuality(toRgba(bitmap, bitmap.width, bitmap.height));
            const s = Math.min(1, 160 / Math.max(bitmap.width, bitmap.height));
            const thumb = await canvasToBlob(drawToCanvas(bitmap, bitmap.width * s, bitmap.height * s), 'image/jpeg', 0.7);
            bitmap.close();
            // heavily clipped frames make poor cut-outs
            found.push({ time, thumb, sharpness: q.sharpness * (1 - Math.min(0.6, q.over + q.under)), signature: q.signature });
            if (live) setBusy('Finding the sharpest frames', (index + 1) / total);
          },
        });
        if (!live) return;
        if (!found.length) throw new Error('No frames could be read from this video.');
        const pick = await algo.selectKeyframes(found, 8);
        const ks = pick.map((i) => found[i]);
        setKeys(ks);
        let best = 0;
        ks.forEach((k, i) => { if (k.sharpness > ks[best].sharpness) best = i; });
        setBusy(null);
        await choose(ks, best);
      } catch (e) {
        console.error(e);
        toast(e instanceof Error ? e.message : String(e), 'error');
        setBusy(null);
      }
    })();
    return () => { live = false; };
  }, []);

  const choose = async (ks: Key[], i: number) => {
    setCurrent(i);
    const bmp = await withBusy('Loading frame', () => grabVideoFrameAt(source, ks[i].time, 2048));
    if (bmp) await loadFrame(bmp);
  };

  const onTap = (e: PointerEvent) => {
    if (!frame || !picker.ready || picker.working) return;
    const r = boxRef.current!.getBoundingClientRect();
    picker.tap(((e.clientX - r.left) / r.width) * frame.width, ((e.clientY - r.top) / r.height) * frame.height, addNeg && picker.points.length ? 0 : 1);
  };

  const lift = async () => {
    if (!frame || !picker.mask) return;
    const l = await withBusy('Lifting with a clean edge', () => liftSelection(frame, picker.mask!, { hq: app.hqMatte, source: 'store', name: `Furniture ${app.artifacts.filter((a) => a.source === 'store').length + 1}` }));
    if (l) setResult(l.artifact);
  };
  const setDim = (dim: 'width' | 'height' | 'depth') => (m: number) => result && setResult(applyMeasuredSize(result, dim, m));

  return (
    <div class="screen import">
      <header class="bar">
        <Btn icon={I.back} title="Back" onClick={() => (result ? setResult(null) : go({ name: 'home', tab: 'library' }))} />
        <h1>{result ? 'Check the cut-out' : 'Tap the piece you want'}</h1>
      </header>

      {!result && (
        <>
          <div class="viewport">
            {frame && imgUrl && (
              <div class="pick-box" ref={boxRef} style={{ aspectRatio: `${frame.width} / ${frame.height}` }} onPointerDown={onTap}>
                <img src={imgUrl} alt="" draggable={false} />
                <MaskOverlay picker={picker} width={frame.width} height={frame.height} />
              </div>
            )}
          </div>
          {keys.length > 1 && <div class="keys">{keys.map((k, i) => <Thumb k={k} on={i === current} onClick={() => void choose(keys, i)} />)}</div>}
          <div class="panel">
            <div class="panel-title">
              <strong>{!frame ? 'Preparing…' : !picker.ready ? 'Analysing frame…' : picker.working ? 'Selecting…' : picker.mask ? 'Selected' : 'Tap the furniture'}</strong>
              <span class="muted">{keys.length > 1 ? 'Sharpest frames are shown above — pick the angle closest to how it will sit in your room.' : 'Add taps to include missed parts.'}</span>
            </div>
            <div class="row scroll">
              <div class="seg small">
                <button class={!addNeg ? 'on' : ''} onClick={() => setAddNeg(false)}>＋ Add</button>
                <button class={addNeg ? 'on' : ''} onClick={() => setAddNeg(true)}>− Cut</button>
              </div>
              <Btn label="Less" small title="Select a smaller part" disabled={!picker.mask} onClick={() => picker.resize(-1)} />
              <Btn label="More" small title="Select the whole object / group" disabled={!picker.mask} onClick={() => picker.resize(1)} />
              <Btn icon={I.undo} small title="Undo tap" onClick={picker.undo} disabled={!picker.points.length} />
              <Btn icon={I.wand} label="Lift it out" kind="primary" small disabled={!picker.mask} onClick={lift} />
            </div>
          </div>
        </>
      )}

      {result && (
        <>
          <div class="viewport checker">{cutUrl && <img class="cut-preview" src={cutUrl} alt="Cut-out preview" />}</div>
          <div class="panel">
            <label class="field wide"><span>Name</span><input value={result.name} onInput={(e) => setResult({ ...result, name: (e.currentTarget as HTMLInputElement).value })} /></label>
            <p class="muted">{result.sizeIsMeasured ? 'Using your measurement.' : 'Sizes are camera estimates. If the tag lists a dimension, type one in — the rest scale with it.'}</p>
            <div class="row">
              <LengthInput label="Width" value={result.size.width} onCommit={setDim('width')} />
              <LengthInput label="Height" value={result.size.height} onCommit={setDim('height')} />
              <LengthInput label="Depth" value={result.size.depth} onCommit={setDim('depth')} />
            </div>
            <div class="row">
              <Btn label="Redo selection" onClick={() => setResult(null)} />
              <span class="grow" />
              <Btn icon={I.check} label="Save to library" kind="primary" onClick={async () => { await saveArtifact(result); toast('Saved to your library'); go({ name: 'home', tab: 'library' }); }} />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
