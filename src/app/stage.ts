/**
 * The compositor. One WebGL canvas that shows a scene photo with true-to-size furniture cut-outs standing on
 * its floor. Everything lives in metric world space (floor y=0, camera at (0,h,0)), so a cut-out dragged
 * further away shrinks with correct perspective and is hidden by anything in the photo that is closer.
 *
 *  photo mode : background = (photo + inpainted removals); cut-outs test against the scene depth map in their
 *               fragment shader (soft, biased occlusion — far nicer than a hard z-buffer on monocular depth).
 *  orbit mode : the photo becomes a depth-displaced mesh you can orbit — a 3D peek at what the app understood.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Artifact, FloatImage, Placement, Scene, Variant, Vec3 } from '../core/types';
import { camToWorld, floorDepthAt, rayFloorHit, unproject, worldFromCamRotation } from '../geometry';
import { decode, makeCanvas, meanLight } from './img';
import { ensureMetric } from './pipeline';

const SPRITE_VS = /* glsl */ `
varying vec2 vUv; varying float vViewZ;
void main(){ vUv = uv; vec4 mv = modelViewMatrix * vec4(position,1.0); vViewZ = -mv.z; gl_Position = projectionMatrix * mv; }`;
const OCCLUSION = /* glsl */ `
uniform sampler2D sceneDepth; uniform vec2 resolution; uniform float useOcclusion; uniform float biasScale;
float visibility(float zf){
  if (useOcclusion < 0.5) return 1.0;
  vec2 suv = vec2(gl_FragCoord.x / resolution.x, 1.0 - gl_FragCoord.y / resolution.y);
  float zs = texture2D(sceneDepth, suv).r;
  float bias = (zf * 0.05 + 0.04) * biasScale;
  float soft = zf * 0.015 + 0.01;
  return smoothstep(-soft, soft, zs - (zf - bias));
}`;
const SPRITE_FS = /* glsl */ `
precision highp float;
uniform sampler2D map; uniform vec3 gain; uniform float opacity;
varying vec2 vUv; varying float vViewZ;
${OCCLUSION}
void main(){
  vec4 c = texture2D(map, vUv);           // premultiplied alpha
  c.rgb = min(c.rgb * gain, vec3(c.a));
  c *= visibility(vViewZ) * opacity;
  if (c.a < 0.003) discard;
  gl_FragColor = c;
}`;
const SHADOW_FS = /* glsl */ `
precision highp float;
uniform float strength; varying vec2 vUv; varying float vViewZ;
${OCCLUSION}
void main(){
  float r = length((vUv - 0.5) * 2.0);
  float a = strength * smoothstep(1.0, 0.15, r);
  a *= visibility(vViewZ);
  gl_FragColor = vec4(0.0, 0.0, 0.0, a);
}`;
const RAW_VS = /* glsl */ `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`;
const RAW_FS = /* glsl */ `precision highp float; uniform sampler2D map; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(map, vUv).rgb, 1.0); }`;

interface Sprite {
  placement: Placement;
  artifact: Artifact;
  mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  shadow: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  outline: THREE.LineLoop;
  alpha: { w: number; h: number; data: Uint8ClampedArray };
}

interface ViewTex { texture: THREE.Texture; alpha: Sprite['alpha'] }

export type StageMode = 'photo' | 'orbit';

export class Stage {
  readonly frameEl: HTMLDivElement;
  readonly overlay: HTMLDivElement;
  readonly canvas: HTMLCanvasElement;
  mode: StageMode = 'photo';
  interactive = true;
  onSelect?: (placementId: string | null) => void;
  /** Fired continuously while a placement is dragged / scaled, and once more with done=true. */
  onPlacementChange?: (p: Placement, done: boolean) => void;

  private renderer: THREE.WebGLRenderer;
  private world = new THREE.Scene();
  private bgScene = new THREE.Scene();
  private bgCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private camera = new THREE.PerspectiveCamera(60, 1, 0.05, 200);
  private photoPose = { position: new THREE.Vector3(), quaternion: new THREE.Quaternion() };
  private controls: OrbitControls;
  private bgMat: THREE.ShaderMaterial;
  private colorCanvas: HTMLCanvasElement | null = null;
  private colorTex: THREE.CanvasTexture | null = null;
  private baseTex: THREE.Texture | null = null;
  private depthTex: THREE.DataTexture | null = null;
  private depth: FloatImage | null = null;
  private relief: THREE.Mesh | null = null;
  private reliefDirty = true;
  private floorGrid: THREE.GridHelper;
  private sprites = new Map<string, Sprite>();
  private viewTex = new Map<string, Promise<ViewTex>>();
  private patchCache = new Map<string, Promise<ImageBitmap>>();
  private scene: Scene | null = null;
  private artifacts = new Map<string, Artifact>();
  private selected: string | null = null;
  private showOriginal = false;
  private sceneLight: Vec3 = [0.2, 0.2, 0.2];
  private raf = 0;
  private ro: ResizeObserver;
  private disposed = false;
  private token = 0;

  constructor(private container: HTMLElement) {
    this.frameEl = document.createElement('div');
    this.frameEl.className = 'stage-frame';
    this.overlay = document.createElement('div');
    this.overlay.className = 'stage-overlay';
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.renderer.autoClear = false;
    this.renderer.setClearColor(0x0b0d10, 1);
    this.canvas = this.renderer.domElement;
    this.frameEl.append(this.canvas, this.overlay);
    container.append(this.frameEl);

    this.bgMat = new THREE.ShaderMaterial({ vertexShader: RAW_VS, fragmentShader: RAW_FS, uniforms: { map: { value: null } }, depthTest: false, depthWrite: false });
    this.bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.bgMat));

    this.floorGrid = new THREE.GridHelper(20, 40, 0x38bdf8, 0x2a3440);
    (this.floorGrid.material as THREE.Material).transparent = true;
    (this.floorGrid.material as THREE.Material).opacity = 0.35;
    this.floorGrid.visible = false;
    this.world.add(this.floorGrid);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enabled = false;
    this.controls.enableDamping = false;
    this.controls.addEventListener('change', () => { this.faceSprites(); this.requestRender(); });

    this.ro = new ResizeObserver(() => this.layout());
    this.ro.observe(container);
    this.bindPointer();
  }

  /* ------------------------------ scene ------------------------------ */

  get frame() { return this.scene?.frame ?? null; }

  async setScene(scene: Scene, artifacts: Artifact[]) {
    this.scene = scene;
    this.setArtifacts(artifacts);
    const rt = await ensureMetric(scene.frame, scene.references);
    if (this.disposed) return;
    const { frame } = scene;
    const k = frame.intrinsics, c = frame.calibration!;
    this.sceneLight = meanLight(rt.bitmap);

    // Camera: OpenCV camera frame → three.js camera frame is diag(1,-1,-1).
    const R = worldFromCamRotation(c.upCam);
    const m = new THREE.Matrix4().set(
      R[0], -R[1], -R[2], 0,
      R[3], -R[4], -R[5], c.cameraHeight,
      R[6], -R[7], -R[8], 0,
      0, 0, 0, 1);
    m.decompose(this.photoPose.position, this.photoPose.quaternion, new THREE.Vector3());
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(k.height / (2 * k.fy)));
    this.camera.aspect = k.width / k.height;
    this.camera.updateProjectionMatrix();
    this.resetCamera();

    this.baseTex?.dispose();
    const base = makeCanvas(frame.width, frame.height);
    base.getContext('2d')!.drawImage(rt.bitmap, 0, 0);
    this.baseTex = new THREE.CanvasTexture(base);
    this.baseTex.colorSpace = THREE.NoColorSpace;
    this.layout();
    await this.setVariant(scene.variants[scene.activeVariant] ?? scene.variants[0]);
  }

  setArtifacts(artifacts: Artifact[]) {
    this.artifacts = new Map(artifacts.map((a) => [a.id, a]));
  }

  /** Rebuilds colour + depth composites and sprites for a variant. Cheap enough to call on every edit. */
  async setVariant(variant: Variant) {
    const scene = this.scene;
    if (!scene) return;
    const my = ++this.token;
    const rt = await ensureMetric(scene.frame, scene.references);
    const patches = await Promise.all(variant.removals.map((r) => {
      let p = this.patchCache.get(r.id);
      if (!p) { p = decode(r.patch); this.patchCache.set(r.id, p); }
      return p;
    }));
    const texes = await Promise.all(variant.placements.map((p) => this.loadView(p)));
    if (my !== this.token || this.disposed) return;

    // colour composite
    const { frame } = scene;
    if (!this.colorCanvas) this.colorCanvas = makeCanvas(frame.width, frame.height);
    const cc = this.colorCanvas;
    if (cc.width !== frame.width || cc.height !== frame.height) { cc.width = frame.width; cc.height = frame.height; }
    const ctx = cc.getContext('2d')!;
    ctx.drawImage(rt.bitmap, 0, 0);
    variant.removals.forEach((r, i) => ctx.drawImage(patches[i], r.rect.x, r.rect.y, r.rect.width, r.rect.height));
    if (!this.colorTex || this.colorTex.image !== cc) {
      this.colorTex?.dispose();
      this.colorTex = new THREE.CanvasTexture(cc);
      this.colorTex.colorSpace = THREE.NoColorSpace;
      this.colorTex.minFilter = THREE.LinearFilter;
      this.colorTex.generateMipmaps = false;
    }
    this.colorTex.needsUpdate = true;

    // depth composite (depth-map resolution)
    const base = rt.metric!;
    const d = new Float32Array(base.data);
    const sx = base.width / frame.width, sy = base.height / frame.height;
    for (const r of variant.removals) {
      const x0 = Math.max(0, Math.floor(r.rect.x * sx)), y0 = Math.max(0, Math.floor(r.rect.y * sy));
      const pd = r.depth;
      for (let y = 0; y < pd.height; y++) {
        const yy = y0 + y;
        if (yy >= base.height) break;
        for (let x = 0; x < pd.width; x++) {
          const xx = x0 + x;
          if (xx >= base.width) break;
          const v = pd.data[y * pd.width + x];
          if (v > 0 && isFinite(v)) d[yy * base.width + xx] = v;
        }
      }
    }
    this.depth = { width: base.width, height: base.height, data: d };
    const half = new Uint16Array(d.length);
    for (let i = 0; i < d.length; i++) half[i] = THREE.DataUtils.toHalfFloat(Math.min(d[i], 60000));
    this.depthTex?.dispose();
    this.depthTex = new THREE.DataTexture(half, base.width, base.height, THREE.RedFormat, THREE.HalfFloatType);
    this.depthTex.minFilter = this.depthTex.magFilter = THREE.LinearFilter;
    this.depthTex.needsUpdate = true;
    this.reliefDirty = true;

    // sprites
    const keep = new Set(variant.placements.map((p) => p.id));
    for (const [id, s] of this.sprites) if (!keep.has(id)) { this.dropSprite(s); this.sprites.delete(id); }
    variant.placements.forEach((p, i) => {
      const tex = texes[i];
      const art = this.artifacts.get(p.artifactId);
      if (!tex || !art) return;
      let s = this.sprites.get(p.id);
      if (!s) { s = this.makeSprite(p, art, tex); this.sprites.set(p.id, s); }
      s.placement = p; s.artifact = art;
      s.mesh.material.uniforms.map.value = tex.texture;
      s.alpha = tex.alpha;
      this.updateSprite(s);
    });
    if (this.selected && !this.sprites.has(this.selected)) this.select(null);
    for (const s of this.sprites.values()) this.bindDepth(s);
    if (this.mode === 'orbit') this.buildRelief();
    this.applyMode();
    this.requestRender();
  }

  private loadView(p: Placement): Promise<ViewTex | null> {
    const art = this.artifacts.get(p.artifactId);
    const view = art?.views[p.viewIndex] ?? art?.views[0];
    if (!art || !view) return Promise.resolve(null);
    const key = `${art.id}:${art.views.indexOf(view)}`;
    let t = this.viewTex.get(key);
    if (!t) {
      t = decode(view.cutout).then((bmp) => {
        const c = makeCanvas(bmp.width, bmp.height);
        const ctx = c.getContext('2d', { willReadFrequently: true })!;
        ctx.drawImage(bmp, 0, 0);
        const texture = new THREE.CanvasTexture(c);
        texture.colorSpace = THREE.NoColorSpace;
        texture.premultiplyAlpha = true;
        texture.anisotropy = 4;
        const aw = Math.min(256, bmp.width), ah = Math.max(1, Math.round((bmp.height * aw) / bmp.width));
        const small = makeCanvas(aw, ah);
        const sctx = small.getContext('2d', { willReadFrequently: true })!;
        sctx.drawImage(bmp, 0, 0, aw, ah);
        const id = sctx.getImageData(0, 0, aw, ah);
        bmp.close();
        return { texture, alpha: { w: aw, h: ah, data: id.data } };
      });
      this.viewTex.set(key, t);
    }
    return t;
  }

  private occlusionUniforms() {
    return { sceneDepth: { value: this.depthTex }, resolution: { value: new THREE.Vector2(1, 1) }, useOcclusion: { value: 1 }, biasScale: { value: 1 } };
  }

  private makeSprite(p: Placement, artifact: Artifact, tex: ViewTex): Sprite {
    const geo = new THREE.PlaneGeometry(1, 1);
    geo.translate(0, 0.5, 0);
    const mat = new THREE.ShaderMaterial({
      vertexShader: SPRITE_VS, fragmentShader: SPRITE_FS, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      uniforms: { map: { value: tex.texture }, gain: { value: new THREE.Vector3(1, 1, 1) }, opacity: { value: 1 }, ...this.occlusionUniforms() },
    });
    const mesh = new THREE.Mesh(geo, mat);
    const sgeo = new THREE.PlaneGeometry(1, 1);
    sgeo.rotateX(-Math.PI / 2);
    const smat = new THREE.ShaderMaterial({
      vertexShader: SPRITE_VS, fragmentShader: SHADOW_FS, transparent: true, depthWrite: false,
      uniforms: { strength: { value: 0.42 }, ...this.occlusionUniforms() },
    });
    smat.uniforms.biasScale.value = 2.5;
    const shadow = new THREE.Mesh(sgeo, smat);
    const og = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-0.5, 0, 0), new THREE.Vector3(0.5, 0, 0), new THREE.Vector3(0.5, 1, 0), new THREE.Vector3(-0.5, 1, 0)]);
    const outline = new THREE.LineLoop(og, new THREE.LineBasicMaterial({ color: 0x38bdf8, depthTest: false, transparent: true }));
    outline.visible = false;
    outline.renderOrder = 10000;
    mesh.add(outline);
    this.world.add(shadow, mesh);
    return { placement: p, artifact, mesh, shadow, outline, alpha: tex.alpha };
  }

  private dropSprite(s: Sprite) {
    this.world.remove(s.mesh, s.shadow);
    s.mesh.geometry.dispose(); s.mesh.material.dispose(); s.shadow.geometry.dispose(); s.shadow.material.dispose();
  }

  private bindDepth(s: Sprite) {
    s.mesh.material.uniforms.sceneDepth.value = this.depthTex;
    s.shadow.material.uniforms.sceneDepth.value = this.depthTex;
  }

  private updateSprite(s: Sprite) {
    const p = s.placement;
    const view = s.artifact.views[p.viewIndex] ?? s.artifact.views[0];
    const w = view.metric.width * p.scale, h = view.metric.height * p.scale;
    s.mesh.scale.set(p.flipped ? -w : w, h, 1);
    s.mesh.position.set(p.position[0], p.position[1] - view.metric.groundOffset * p.scale, p.position[2]);
    const g = s.mesh.material.uniforms.gain.value as THREE.Vector3;
    if (p.matchLighting && view.sourceLight) {
      const f = (i: number) => Math.pow(Math.min(1.45, Math.max(0.7, Math.pow((this.sceneLight[i] + 0.02) / (view.sourceLight![i] + 0.02), 0.6))), 1 / 2.2);
      g.set(f(0), f(1), f(2));
    } else g.set(1, 1, 1);
    // contact shadow sits under the body of the object, behind its front edge
    const depth = Math.min(Math.max(s.artifact.size.depth, s.artifact.size.width * 0.25), s.artifact.size.width * 1.2) * p.scale;
    const objW = s.artifact.size.width * p.scale;
    s.shadow.scale.set(objW * 1.3, 1, depth * 1.5);
    s.shadow.visible = p.position[1] < 0.08;
    this.faceSprite(s);
  }

  private faceSprite(s: Sprite) {
    const p = s.placement;
    const cam = this.mode === 'photo' ? this.photoPose.position : this.camera.position;
    const dx = cam.x - p.position[0], dz = cam.z - p.position[2];
    const base = Math.atan2(this.photoPose.position.x - p.position[0], this.photoPose.position.z - p.position[2]);
    // In orbit mode the cut-out keeps turning toward the viewer so it never collapses to a line.
    const face = this.mode === 'photo' ? base : Math.atan2(dx, dz);
    s.mesh.rotation.y = face + p.yaw;
    const l = Math.hypot(this.photoPose.position.x - p.position[0], this.photoPose.position.z - p.position[2]) || 1;
    const depth = s.shadow.scale.z / 1.5;
    s.shadow.rotation.y = base;
    s.shadow.position.set(
      p.position[0] - ((this.photoPose.position.x - p.position[0]) / l) * depth * 0.45, 0.004,
      p.position[2] - ((this.photoPose.position.z - p.position[2]) / l) * depth * 0.45);
    const dist = Math.hypot(dx, dz);
    s.mesh.renderOrder = 1000 - dist;
    s.shadow.renderOrder = 100 - dist * 0.01;
  }
  private faceSprites() { for (const s of this.sprites.values()) this.faceSprite(s); }

  /* ------------------------------ modes ------------------------------ */

  setMode(mode: StageMode) {
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === 'orbit') this.buildRelief();
    else this.resetCamera();
    this.applyMode();
    this.faceSprites();
    this.requestRender();
  }

  setShowOriginal(on: boolean) {
    this.showOriginal = on;
    this.applyMode();
    this.requestRender();
  }

  private applyMode() {
    const orbit = this.mode === 'orbit';
    this.controls.enabled = orbit;
    this.floorGrid.visible = orbit;
    if (this.relief) this.relief.visible = orbit;
    this.bgMat.uniforms.map.value = this.showOriginal ? this.baseTex : this.colorTex;
    for (const s of this.sprites.values()) {
      s.mesh.visible = !this.showOriginal;
      s.shadow.visible = !this.showOriginal && s.placement.position[1] < 0.08;
      s.mesh.material.uniforms.useOcclusion.value = orbit ? 0 : 1;
      s.shadow.material.uniforms.useOcclusion.value = orbit ? 0 : 1;
      s.mesh.material.depthTest = orbit;
      s.shadow.material.depthTest = orbit;
    }
  }

  private resetCamera() {
    this.camera.position.copy(this.photoPose.position);
    this.camera.quaternion.copy(this.photoPose.quaternion);
    this.camera.updateMatrixWorld(true);
    // orbit around a point ~2.5 m in front of the camera on the floor-ish
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.photoPose.quaternion);
    this.controls.target.copy(this.photoPose.position).addScaledVector(fwd, 2.5);
    // A photo only knows one side of the room: keep the 3D peek within the range that still looks right.
    this.controls.minAzimuthAngle = -Infinity; this.controls.maxAzimuthAngle = Infinity;
    this.controls.minPolarAngle = 0; this.controls.maxPolarAngle = Math.PI;
    this.controls.update();
    const az = this.controls.getAzimuthalAngle(), pol = this.controls.getPolarAngle();
    this.controls.minAzimuthAngle = az - 0.6; this.controls.maxAzimuthAngle = az + 0.6;
    this.controls.minPolarAngle = Math.max(0.15, pol - 0.5); this.controls.maxPolarAngle = Math.min(Math.PI / 2 + 0.1, pol + 0.25);
    this.controls.minDistance = 0.8; this.controls.maxDistance = 6;
    this.controls.rotateSpeed = 0.5;
  }

  /** Depth-displaced mesh of the photo; triangles across depth discontinuities are dropped. */
  private buildRelief() {
    if (!this.reliefDirty || !this.depth || !this.scene) return;
    this.reliefDirty = false;
    const { frame } = this.scene;
    const k = frame.intrinsics, c = frame.calibration!, d = this.depth;
    const step = Math.max(1, Math.round(Math.max(d.width, d.height) / 280));
    const gw = Math.floor((d.width - 1) / step) + 1, gh = Math.floor((d.height - 1) / step) + 1;
    const pos = new Float32Array(gw * gh * 3), uv = new Float32Array(gw * gh * 2), zs = new Float32Array(gw * gh);
    const fx = frame.width / d.width, fy = frame.height / d.height;
    for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
      const x = i * step, y = j * step, z = Math.min(d.data[y * d.width + x], 40);
      const p = camToWorld(unproject((x + 0.5) * fx, (y + 0.5) * fy, z, k), c);
      const o = j * gw + i;
      pos.set(p, o * 3); zs[o] = z;
      uv[o * 2] = (x + 0.5) / d.width; uv[o * 2 + 1] = 1 - (y + 0.5) / d.height;
    }
    const idx: number[] = [];
    for (let j = 0; j < gh - 1; j++) for (let i = 0; i < gw - 1; i++) {
      const a = j * gw + i, b = a + 1, e = a + gw, f = e + 1;
      const mn = Math.min(zs[a], zs[b], zs[e], zs[f]), mx = Math.max(zs[a], zs[b], zs[e], zs[f]);
      if (mx / mn > 1.1) continue;
      idx.push(a, e, b, b, e, f);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex(idx);
    if (this.relief) { this.world.remove(this.relief); this.relief.geometry.dispose(); }
    const mat = new THREE.ShaderMaterial({ vertexShader: RAW_VS, fragmentShader: RAW_FS, uniforms: { map: { value: this.colorTex } }, side: THREE.DoubleSide });
    this.relief = new THREE.Mesh(g, mat);
    this.relief.renderOrder = -1;
    this.world.add(this.relief);
  }

  /* --------------------------- interaction --------------------------- */

  select(id: string | null) {
    if (this.selected === id) return;
    this.selected = id;
    for (const [pid, s] of this.sprites) s.outline.visible = pid === id;
    this.onSelect?.(id);
    this.requestRender();
  }
  get selectedId() { return this.selected; }

  /** Client coords → pixel coords in the scene photo (photo mode). */
  clientToImage(clientX: number, clientY: number): [number, number] | null {
    const f = this.frame;
    if (!f) return null;
    const r = this.canvas.getBoundingClientRect();
    const u = ((clientX - r.left) / r.width) * f.width, v = ((clientY - r.top) / r.height) * f.height;
    return u < 0 || v < 0 || u > f.width || v > f.height ? null : [u, v];
  }

  private ray(clientX: number, clientY: number): THREE.Ray {
    const r = this.canvas.getBoundingClientRect();
    const rc = new THREE.Raycaster();
    rc.setFromCamera(new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -(((clientY - r.top) / r.height) * 2 - 1)), this.camera);
    return rc.ray;
  }

  /** Where a screen point lands on the floor (y = height), world coords. */
  floorPoint(clientX: number, clientY: number, height = 0): Vec3 | null {
    const ray = this.ray(clientX, clientY);
    if (ray.direction.y > -0.02) return null;
    const t = (height - ray.origin.y) / ray.direction.y;
    if (t <= 0 || t > 60) return null;
    return [ray.origin.x + ray.direction.x * t, height, ray.origin.z + ray.direction.z * t];
  }

  /** A sensible default spot for a new object: open, visible floor nearest the lower-middle of the view. */
  defaultSpot(): Vec3 {
    const f = this.frame, d = this.depth;
    if (f && d && f.calibration) {
      const k = f.intrinsics, c = f.calibration;
      let best: Vec3 | null = null, bestCost = Infinity;
      const boxes: number[][] = [];
      const v3 = new THREE.Vector3();
      this.camera.updateMatrixWorld();
      for (const sp of this.sprites.values()) {
        sp.mesh.updateMatrixWorld();
        let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
        for (const [lx, ly] of [[-0.5, 0], [0.5, 0], [-0.5, 1], [0.5, 1]]) {
          v3.set(lx, ly, 0).applyMatrix4(sp.mesh.matrixWorld).project(this.camera);
          const sx = v3.x * 0.5 + 0.5, sy = 0.5 - v3.y * 0.5;
          x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
        }
        boxes.push([x0 - 0.06, y0 - 0.02, x1 + 0.06, y1 + 0.08]);
      }
      for (let gy = 0.45; gy <= 0.97; gy += 0.04) for (let gx = 0.08; gx <= 0.93; gx += 0.05) {
        const u = gx * f.width, v = gy * f.height;
        const fz = floorDepthAt(u, v, k, c);
        if (!isFinite(fz) || fz > 9) continue;
        // is the floor actually what the photo shows here (nothing standing on it)?
        const z = d.data[Math.min(d.height - 1, Math.floor(gy * d.height)) * d.width + Math.min(d.width - 1, Math.floor(gx * d.width))];
        if (Math.abs(z - fz) > 0.07 * fz) continue;
        const hit = rayFloorHit(u, v, k, c);
        if (!hit) continue;
        // keep clear of things already placed (anything inside a cut-out's on-screen box would be hidden or overlap)
        if (boxes.some((bx) => gx > bx[0] && gx < bx[2] && gy > bx[1] && gy < bx[3])) continue;
        const cost = Math.abs(gx - 0.5) + Math.abs(gy - 0.8) * 1.5;
        if (cost < bestCost) { bestCost = cost; best = hit; }
      }
      if (best) return best;
    }
    const r = this.canvas.getBoundingClientRect();
    for (const fy of [0.72, 0.82, 0.9, 0.97]) {
      const p = this.floorPoint(r.left + r.width / 2, r.top + r.height * fy);
      if (p && Math.hypot(p[0], p[2]) < 8) return p;
    }
    return [0, 0, -2.5];
  }

  private pick(clientX: number, clientY: number): Sprite | null {
    const ray = this.ray(clientX, clientY);
    let best: Sprite | null = null, bestT = Infinity;
    const inv = new THREE.Matrix4(), o = new THREE.Vector3(), d = new THREE.Vector3();
    for (const s of this.sprites.values()) {
      s.mesh.updateMatrixWorld();
      inv.copy(s.mesh.matrixWorld).invert();
      o.copy(ray.origin).applyMatrix4(inv);
      d.copy(ray.direction).transformDirection(inv);
      if (Math.abs(d.z) < 1e-6) continue;
      const t = -o.z / d.z;
      const x = o.x + d.x * t, y = o.y + d.y * t;
      if (x < -0.5 || x > 0.5 || y < 0 || y > 1) continue;
      const wp = new THREE.Vector3(x, y, 0).applyMatrix4(s.mesh.matrixWorld);
      const dist = wp.distanceTo(ray.origin);
      if (wp.sub(ray.origin).dot(ray.direction) <= 0) continue;
      const ax = Math.min(s.alpha.w - 1, Math.floor((x + 0.5) * s.alpha.w)), ay = Math.min(s.alpha.h - 1, Math.floor((1 - y) * s.alpha.h));
      // generous hit target: any opaque pixel within a few texels
      let hit = false;
      for (let oy = -3; oy <= 3 && !hit; oy += 3) for (let ox = -3; ox <= 3 && !hit; ox += 3) {
        const px = Math.min(s.alpha.w - 1, Math.max(0, ax + ox)), py = Math.min(s.alpha.h - 1, Math.max(0, ay + oy));
        if (s.alpha.data[(py * s.alpha.w + px) * 4 + 3] > 40) hit = true;
      }
      if (hit && dist < bestT) { bestT = dist; best = s; }
    }
    return best;
  }

  private bindPointer() {
    const pts = new Map<number, { x: number; y: number }>();
    let drag: { s: Sprite; off: [number, number]; moved: boolean } | null = null;
    let pinch: { s: Sprite; dist: number; ang: number; scale: number; yaw: number } | null = null;
    const el = this.canvas;
    el.style.touchAction = 'none';

    el.addEventListener('pointerdown', (e) => {
      if (!this.interactive || this.showOriginal) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pts.size === 2 && this.selected) {
        const s = this.sprites.get(this.selected);
        const [a, b] = [...pts.values()];
        if (s) {
          pinch = { s, dist: Math.hypot(a.x - b.x, a.y - b.y) || 1, ang: Math.atan2(b.y - a.y, b.x - a.x), scale: s.placement.scale, yaw: s.placement.yaw };
          drag = null;
          this.controls.enabled = false;
          e.stopImmediatePropagation();
        }
        return;
      }
      if (pts.size !== 1) return;
      const s = this.pick(e.clientX, e.clientY);
      if (s) {
        this.select(s.placement.id);
        const hit = this.floorPoint(e.clientX, e.clientY, s.placement.position[1]);
        drag = { s, off: hit ? [s.placement.position[0] - hit[0], s.placement.position[2] - hit[2]] : [0, 0], moved: false };
        el.setPointerCapture(e.pointerId);
        this.controls.enabled = false;
        e.stopImmediatePropagation();
      } else if (this.mode === 'photo') this.select(null);
    }, true);

    el.addEventListener('pointermove', (e) => {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && pts.size >= 2) {
        const [a, b] = [...pts.values()];
        const p = pinch.s.placement;
        p.scale = Math.min(4, Math.max(0.25, pinch.scale * (Math.hypot(a.x - b.x, a.y - b.y) / pinch.dist)));
        let da = Math.atan2(b.y - a.y, b.x - a.x) - pinch.ang;
        while (da > Math.PI) da -= 2 * Math.PI;
        while (da < -Math.PI) da += 2 * Math.PI;
        if (Math.abs(da) > 0.12) p.yaw = pinch.yaw - (da - Math.sign(da) * 0.12);
        this.updateSprite(pinch.s);
        this.onPlacementChange?.(p, false);
        this.requestRender();
        return;
      }
      if (!drag) return;
      const p = drag.s.placement;
      const hit = this.floorPoint(e.clientX, e.clientY, p.position[1]);
      if (!hit) return;
      const nx = hit[0] + drag.off[0], nz = hit[2] + drag.off[1];
      const cam = this.photoPose.position;
      const dist = Math.hypot(nx - cam.x, nz - cam.z);
      if (dist < 0.3 || dist > 40) return;
      p.position = [nx, p.position[1], nz];
      drag.moved = true;
      this.updateSprite(drag.s);
      this.onPlacementChange?.(p, false);
      this.requestRender();
    });

    const end = (e: PointerEvent) => {
      pts.delete(e.pointerId);
      if (pinch && pts.size < 2) { this.onPlacementChange?.(pinch.s.placement, true); pinch = null; }
      if (drag && pts.size === 0) { if (drag.moved) this.onPlacementChange?.(drag.s.placement, true); drag = null; }
      if (pts.size === 0) this.controls.enabled = this.mode === 'orbit';
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
  }

  /** Re-reads a placement the UI changed (scale / flip / lighting / height). */
  refreshPlacement(id: string) {
    const s = this.sprites.get(id);
    if (s) { this.updateSprite(s); this.requestRender(); }
  }

  /* ------------------------------ render ----------------------------- */

  private layout() {
    const f = this.frame;
    const cw = this.container.clientWidth, ch = this.container.clientHeight;
    if (!f || !cw || !ch) return;
    const s = Math.min(cw / f.width, ch / f.height);
    const w = Math.max(1, Math.floor(f.width * s)), h = Math.max(1, Math.floor(f.height * s));
    this.frameEl.style.width = `${w}px`;
    this.frameEl.style.height = `${h}px`;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, true);
    this.requestRender();
  }

  requestRender() {
    if (this.raf || this.disposed) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.render(); });
  }

  private render() {
    if (this.disposed || !this.scene) return;
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    for (const s of this.sprites.values()) {
      (s.mesh.material.uniforms.resolution.value as THREE.Vector2).copy(size);
      (s.shadow.material.uniforms.resolution.value as THREE.Vector2).copy(size);
    }
    this.renderer.clear();
    if (this.mode === 'photo') {
      this.renderer.render(this.bgScene, this.bgCam);
      this.renderer.clearDepth();
    }
    this.renderer.render(this.world, this.camera);
  }

  /** Full-resolution render of the current variant (photo mode), without selection chrome. */
  async snapshot(type = 'image/jpeg'): Promise<Blob> {
    const f = this.frame!;
    const prevSel = this.selected, prevMode = this.mode;
    for (const s of this.sprites.values()) s.outline.visible = false;
    if (prevMode !== 'photo') this.setMode('photo');
    const cssW = this.canvas.clientWidth, cssH = this.canvas.clientHeight, pr = this.renderer.getPixelRatio();
    const scale = Math.min(1, 2048 / Math.max(f.width, f.height));
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(Math.round(f.width * scale), Math.round(f.height * scale), false);
    this.render();
    const blob = await new Promise<Blob>((res, rej) => this.canvas.toBlob((b) => (b ? res(b) : rej(new Error('Snapshot failed'))), type, 0.92));
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(cssW, cssH, false);
    if (prevMode !== 'photo') this.setMode(prevMode);
    for (const [pid, s] of this.sprites) s.outline.visible = pid === prevSel;
    this.render();
    return blob;
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    for (const s of this.sprites.values()) this.dropSprite(s);
    this.viewTex.forEach((p) => p.then((t) => t.texture.dispose()));
    this.patchCache.forEach((p) => p.then((b) => b.close()));
    this.colorTex?.dispose(); this.baseTex?.dispose(); this.depthTex?.dispose();
    this.relief?.geometry.dispose();
    this.renderer.dispose();
    this.frameEl.remove();
  }
}
