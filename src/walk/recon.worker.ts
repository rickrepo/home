/// <reference lib="webworker" />
/** Dense fusion worker. Views stream in one at a time; during `finish` the worker asks the main thread to
 *  re-supply individual views (main re-decodes the JPEG) so full-resolution colour never piles up in memory. */
import type { FuseView } from '../core/walk';
import { WalkFuser } from '../recon';

let fuser: WalkFuser | null = null;
const waiting = new Map<number, (v: FuseView) => void>();
let viewSeq = 0;

type Req =
  | { id: number; op: 'begin' }
  | { id: number; op: 'add'; view: FuseView }
  | { id: number; op: 'finish' }
  | { op: 'view'; token: number; view: FuseView };

self.onmessage = async (e: MessageEvent<Req>) => {
  const m = e.data;
  if (m.op === 'view') { waiting.get(m.token)?.(m.view); waiting.delete(m.token); return; }
  const w = self as unknown as Worker;
  try {
    if (m.op === 'begin') { fuser = new WalkFuser(); w.postMessage({ id: m.id, result: true }); }
    else if (m.op === 'add') {
      if (!fuser) throw new Error('Fuser not started');
      fuser.addView(m.view);
      w.postMessage({ id: m.id, result: true });
    } else if (m.op === 'finish') {
      if (!fuser) throw new Error('Fuser not started');
      const model = await fuser.finish(
        (i) => new Promise<FuseView>((res) => { const token = ++viewSeq; waiting.set(token, res); w.postMessage({ id: m.id, need: i, token }); }),
        (p) => w.postMessage({ id: m.id, progress: p }),
      );
      fuser = null;
      w.postMessage({ id: m.id, result: model }, [
        model.surfels.positions.buffer, model.surfels.normals.buffer, model.surfels.radii.buffer, model.surfels.colors.buffer,
        model.mesh.positions.buffer, model.mesh.indices.buffer, model.mesh.colors.buffer,
      ] as ArrayBuffer[]);
    }
  } catch (err) {
    w.postMessage({ id: m.id, error: err instanceof Error ? err.message : String(err) });
  }
};
