/// <reference lib="webworker" />
/** Feature tracking (live, during capture) and the pose solve (after capture) share one worker so the
 *  tracker's internal keyframe data never has to cross threads. */
import type { GrayImage, Intrinsics, WalkKeyframeInput, WalkSolution } from '../core/walk';
import { FeatureTracker, solveWalk } from '../track';

let tracker: FeatureTracker | null = null;
let tracks: ReturnType<FeatureTracker['finish']> | null = null;

type Req =
  | { id: number; op: 'begin' }
  | { id: number; op: 'push'; gray: GrayImage; isKeyframe: boolean; rotation?: number[]; intrinsics?: Intrinsics }
  | { id: number; op: 'end' }
  | { id: number; op: 'solve'; keyframes: WalkKeyframeInput[]; cameraHeight?: number };

self.onmessage = (e: MessageEvent<Req>) => {
  const m = e.data;
  const post = (result: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage({ id: m.id, result }, transfer);
  try {
    if (m.op === 'begin') { tracker = new FeatureTracker(); tracks = null; post(true); }
    else if (m.op === 'push') {
      if (!tracker) throw new Error('Tracker not started');
      const r = tracker.push(m.gray, m.isKeyframe, m.rotation, m.intrinsics);
      post({ ...r, health: tracker.health });
    } else if (m.op === 'end') {
      if (!tracker) throw new Error('Tracker not started');
      tracks = tracker.finish();
      tracker = null;
      post({ keyframes: tracks.keyframes, tracks: tracks.tracks.length });
    } else if (m.op === 'solve') {
      if (!tracks) throw new Error('No tracks recorded');
      const sol: WalkSolution = solveWalk(tracks, m.keyframes, {
        cameraHeight: m.cameraHeight,
        onProgress: (p) => (self as unknown as Worker).postMessage({ id: m.id, progress: p }),
      });
      post(sol);
    }
  } catch (err) {
    (self as unknown as Worker).postMessage({ id: m.id, error: err instanceof Error ? err.message : String(err) });
  }
};
