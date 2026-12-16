import { render } from 'preact';
import { useEffect } from 'preact/hooks';
import './app/styles.css';
import { init, useApp } from './app/state';
import { Capture } from './app/screens/Capture';
import { Device } from './app/screens/Device';
import { Home } from './app/screens/Home';
import { ImportItem } from './app/screens/ImportItem';
import { RoomView } from './app/screens/RoomView';
import { SceneEditor } from './app/screens/SceneEditor';

function App() {
  const app = useApp();
  useEffect(() => void init(), []);
  const r = app.route;
  return (
    <>
      {!app.ready ? <div class="screen center"><div class="spinner" /></div>
        : r.name === 'home' ? <Home />
        : r.name === 'capture' ? <Capture mode={r.mode} key={r.mode} />
        : r.name === 'scene' ? <SceneEditor id={r.id} key={r.id} />
        : r.name === 'import-item' ? <ImportItem source={r.source} kind={r.kind} upCam={r.upCam} />
        : r.name === 'room' ? <RoomView id={r.id} key={r.id} />
        : <Device />}
      {app.busy && (
        <div class="busy" role="status" aria-live="polite">
          <div class="busy-card">
            <div class="spinner" />
            <div>{app.busy.label}</div>
            {app.busy.progress != null && <div class="progress"><i style={{ width: `${Math.round(app.busy.progress * 100)}%` }} /></div>}
          </div>
        </div>
      )}
      {app.toast && <div class={`toast ${app.toast.kind}`} role="alert">{app.toast.text}</div>}
    </>
  );
}

render(<App />, document.getElementById('app')!);

if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  window.addEventListener('load', () => void navigator.serviceWorker.register('./sw.js').catch(() => {}));
}
