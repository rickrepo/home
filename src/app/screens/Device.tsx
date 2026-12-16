import { useEffect, useState } from 'preact/hooks';
import { detectCapabilities, type Capabilities } from '../../capture';
import type { MlBackendInfo } from '../../ml/client';
import { ml } from '../pipeline';
import { eraseAllData } from '../db';
import { go, setHqMatte, setUnits, toast, useApp, withBusy } from '../state';
import { Btn, I } from '../ui';

const Row = ({ k, v, ok }: { k: string; v: string; ok?: boolean }) => (
  <div class="cap-row"><span>{k}</span><span class={ok == null ? '' : ok ? 'good' : 'bad'}>{v}</span></div>
);

export function Device() {
  const app = useApp();
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [backend, setBackend] = useState<MlBackendInfo | null>(null);
  const [storage, setStorage] = useState('');
  useEffect(() => {
    void detectCapabilities().then(setCaps);
    void ml().backend().then(setBackend).catch(() => {});
    void navigator.storage?.estimate?.().then((e) => setStorage(`${((e.usage ?? 0) / 1e6).toFixed(0)} MB used of ${((e.quota ?? 0) / 1e9).toFixed(1)} GB`));
  }, []);
  const yn = (b?: boolean) => (b ? 'Yes' : 'No');
  return (
    <div class="screen">
      <header class="bar"><Btn icon={I.back} title="Back" onClick={() => go({ name: 'home' })} /><h1>Device & settings</h1></header>
      <main class="content">
        <h3>Preferences</h3>
        <div class="list">
          <div class="cap-row"><span>Units</span>
            <div class="seg small"><button class={app.units === 'imperial' ? 'on' : ''} onClick={() => setUnits('imperial')}>ft / in</button><button class={app.units === 'metric' ? 'on' : ''} onClick={() => setUnits('metric')}>m / cm</button></div></div>
          <div class="cap-row"><span>Fine-edge cut-outs<br /><small class="muted">{backend && !backend.matteAvailable ? 'Not supported by this device\'s GPU — standard edge refinement is used' : 'Extra 115 MB model; slower, best on fabric, plants and thin legs'}</small></span>
            <div class="seg small"><button class={!app.hqMatte ? 'on' : ''} onClick={() => setHqMatte(false)}>Off</button><button class={app.hqMatte ? 'on' : ''} onClick={() => setHqMatte(true)}>On</button></div></div>
          <Btn label="Download models now (for offline use)" onClick={() => withBusy('Preparing models', async () => { const b = await ml().backend(); setBackend(b); await ml().preload(app.hqMatte && b.matteAvailable ? ['depth', 'segment', 'matte'] : ['depth', 'segment']); toast('Models are ready and cached on this device'); })} />
        </div>
        <h3>What this device gives the app</h3>
        {caps ? (
          <div class="list">
            <Row k="On-device AI runs on" v={backend ? `${backend.device.toUpperCase()}${backend.fp16 ? ' · fp16' : ''}${backend.note ? ` (${backend.note})` : ''}` : caps.webgpu ? `WebGPU${caps.webgpuAdapterInfo ? ` · ${caps.webgpuAdapterInfo}` : ''}` : 'CPU (WebAssembly) — slower'} ok={caps.webgpu} />
            <Row k="Camera access" v={caps.secureContext ? yn(caps.getUserMedia) : 'Needs HTTPS'} ok={caps.getUserMedia && caps.secureContext} />
            <Row k="Full-sensor stills (ImageCapture)" v={yn(caps.imageCapture)} ok={caps.imageCapture} />
            <Row k="Motion sensors (gravity, rotation)" v={caps.deviceOrientation ? (caps.orientationNeedsPermission ? 'Yes — asks permission' : 'Yes') : 'No'} ok={caps.deviceOrientation} />
            <Row k="Video recording" v={caps.mediaRecorder ? caps.recorderMimeType ?? 'Yes' : 'No'} ok={caps.mediaRecorder} />
            <Row k="Frame-accurate video decode (WebCodecs)" v={yn(caps.webCodecs)} ok={caps.webCodecs} />
            <Row k="WebXR AR session / depth sensor" v={caps.webxrAr ? (caps.webxrDepth ? 'AR + depth likely' : 'AR') : 'Not exposed by this browser'} />
            <Row k="Keep screen awake" v={yn(caps.wakeLock)} ok={caps.wakeLock} />
            <Row k="Installed as app" v={yn(caps.standalonePwa)} />
            <Row k="Memory / cores" v={`${caps.deviceMemoryGb ?? '?'} GB · ${caps.cores ?? '?'} cores`} />
            <Row k="Local storage" v={storage || '—'} />
          </div>
        ) : <p class="muted">Checking…</p>}
        <h3>Privacy</h3>
        <div class="list">
          <p class="muted">Your photos, videos, cut-outs and room models never leave this device. They are processed on the phone and
            stored only in this browser's storage — there is no server, no account and no upload. The only network traffic is a
            one-time download of the AI models from Hugging Face, and the app is locked so it cannot send data anywhere else.
            Images leave the device only if you tap Share or Save yourself.</p>
          <Btn icon={I.trash} kind="danger" label="Erase everything on this device" onClick={async () => {
            if (!confirm('Delete all scenes, library items, room scans, settings and downloaded models from this device?')) return;
            await withBusy('Erasing', eraseAllData);
            location.reload();
          }} />
        </div>
      </main>
    </div>
  );
}
