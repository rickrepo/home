# Restage

See store furniture in your own room, true to size — using only a phone camera and the browser.
Everything (depth estimation, object cut-outs, background reconstruction, 3D) runs on the device; photos never leave it.

## What it does

| Flow | How |
|---|---|
| **Room scene** | One photo → monocular depth → the floor plane is found and used to turn relative depth into metres. |
| **Lift an object** | Tap it. A segmentation model picks the object, a matting pass snaps the edge to real image edges and removes colour fringe. `Less` / `More` step between part, whole object and group. |
| **Move / remove / replace** | The lifted object becomes a true-to-size cut-out standing on the floor; the hole it leaves is inpainted (colour *and* depth), so new items aren't hidden by furniture that is no longer there. |
| **Furniture from a store** | Record a short video (or take/import a photo). The sharpest, most distinct frames are picked; tap the piece; type a dimension from the tag if you have one. It lands in your library. |
| **Compose** | Drag library items onto the floor. They scale with perspective, are occluded by whatever in the photo is closer, get a contact shadow and optional lighting match. |
| **Looks** | Each scene has any number of looks; switching is instant. Hold the eye button for the original. |
| **Measure / calibrate** | Tap two points for a distance. Type the real length (or your camera height) to lock the scale. |
| **3D** | Every scene can be orbited as a depth-displaced mesh. A guided room scan (turn on the spot, auto-capture) fuses many views into a measured point-cloud model with a floor plan. |

## Run it

```bash
npm install
npm run dev        # http://localhost:5173 (desktop: import photos; camera needs HTTPS or localhost)
npm test           # unit tests (geometry, imaging, capture maths, ML helpers)
node tests/e2e/run.mjs   # end-to-end in headless Chromium, real models (needs network on first run)
npm run build      # static site in dist/
```

**On a phone** the page must be served over HTTPS. It is published with GitHub Pages:
`.github/workflows/pages.yml` builds, tests and deploys on every push to the default branch. One-time setup:
repo **Settings → Pages → Build and deployment → Source: GitHub Actions**. The site is then at
`https://<owner>.github.io/<repo>/` — open it on the phone and use **Add to Home Screen** to install it.
First use downloads the models once (≈ 55–140 MB depending on the GPU path) and caches them; after that the app
opens offline.

## Architecture

```
src/core      shared types + coordinate conventions (read types.ts first)
src/capture   camera (max resolution, lens choice, zoom/torch/focus, full-sensor stills, recording),
              motion sensors → gravity + rotation, video frame extraction, scan guidance, capability report
src/ml        Web Worker running ONNX models via transformers.js — WebGPU first, WASM fallback
              · Depth Anything V2 Small (depth) · SlimSAM (tap-to-segment) · BiRefNet-lite (optional fine matte)
src/imaging   pure-TS matting, colour decontamination, PatchMatch inpainting, frame quality, colour match
src/geometry  floor-plane calibration of monocular depth, measurement, object sizing, room-scan fusion
src/app       UI (Preact), storage (IndexedDB), pipeline, and the three.js compositor (stage.ts)
```

Heavy work never runs on the UI thread: neural nets in the ML worker (GPU), classical vision in `algo.worker.ts` (CPU).

### How depth becomes metric

Depth Anything outputs inverse depth up to an unknown scale and shift: `z = 1 / (a·raw + b)`.
Floor pixels must satisfy `up · P = −h` (h = camera height), which is *linear* in `(a, b)` for a given up
direction — so a robust fit over the floor recovers both. The up direction comes from the motion sensors when the
photo was taken in the app, or is estimated (walls vertical, floor lowest) for imported photos.
`h` is the one thing a single camera cannot see: it is assumed (1.45 m) until you give a camera height or one
real measurement.

### How compositing stays consistent

Everything lives in metric world space (floor `y = 0`). A cut-out is an upright quad whose size was derived by
intersecting its corner rays with the vertical plane through its floor contact, so putting an object back where
it was lifted is pixel-consistent. Occlusion is a soft, biased depth comparison against the scene depth map in
the fragment shader.

## What has and hasn't been verified

Verified here (headless Chromium, real models, real room photos): scene import, depth + floor calibration,
tap selection, lift, move, remove + inpaint, looks, 3D orbit, store photo → library → placement, persistence.
Camera, recording and frame extraction were verified with a fake camera.

**Not yet verified on a real phone:** motion-sensor conventions on iOS/Android, WebGPU speed and the fp16 model
path, zoom/torch/focus controls, the guided room scan end to end (its fusion is tested on synthetic scans and
on re-rendered views of a real photo, not on a real sweep).

## Known limits

- **Scale** is a guess until you measure something. On a test photo, 2.03 m doors measured 2.21 m with the
  assumed camera height and 2.03–2.05 m after one reference.
- **Cut-outs are 2.5D.** A piece keeps the angle it was filmed from; choose the store frame closest to how it
  will sit in the room. True 3D reconstruction of furniture from video is not done yet.
- **Edges** are clean where object and background differ; where colours match (dark leg on dark shadow) they can
  be ragged by a few pixels. The fine-matte model needs a GPU with ≥ 11 storage buffers per shader stage and is
  hidden where unsupported.
- **Inpainting** is classical: convincing on carpet/texture, soft or smeared on structured backgrounds (a wall
  with furniture edges behind the removed piece).
- **Room scan** assumes you turn on the spot; one scan = one room. Joining rooms into a whole-house model is not
  implemented.
- **Browsers do not expose LiDAR / ARKit depth.** WebXR depth exists only on Android Chrome and is detected but
  not used yet.
