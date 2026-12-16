/**
 * Contracts for the walk-through scanner (v2): the user walks around a room filming; we recover where the
 * camera was for every keyframe, fuse all views into one dense surface model, and render it as blended
 * surface splats ("surfels") — a gap-free, photo-textured 3D replica.
 *
 *   capture  →  FeatureTracker (live, cheap)  →  depth per keyframe (ML)  →  solveWalk (poses + metric depth)
 *            →  WalkFuser (dense fusion → surfels + mesh)  →  SplatView (render / virtual tour)
 *
 * Conventions are those of core/types.ts: camera frame OpenCV (+X right, +Y down, +Z forward), world gravity
 * aligned with +Y up and the floor at y = 0, metres. A pose is camera-to-world:  P_world = R · P_cam + t.
 */
import type { GrayImage, Intrinsics, RawDepth, RgbaImage, Vec3 } from './types';

export interface Pose {
  /** Row-major 3x3 camera-to-world rotation. */
  R: number[];
  /** Camera centre in world coordinates. */
  t: Vec3;
}

/* ------------------------------ tracking ------------------------------ */

/** A 2D feature followed through the video. Only its positions in KEYFRAMES are kept. */
export interface Track {
  /** Keyframe index and pixel position (in tracking-image pixels, see TrackSet.width/height). */
  obs: { kf: number; x: number; y: number }[];
}
export interface TrackSet {
  /** Size of the grayscale tracking images the coordinates refer to. */
  width: number;
  height: number;
  keyframes: number;
  tracks: Track[];
}

/** Everything the solver knows about one keyframe. */
export interface WalkKeyframeInput {
  /** Intrinsics of the camera, expressed for ANY image size (scale to the tracking image with scaleIntrinsics). */
  intrinsics: Intrinsics;
  /** Camera-to-world rotation from the phone's orientation sensors (world +Y up, arbitrary slowly drifting yaw). Optional. */
  sensorRotation?: number[];
  /** Monocular depth network output for this keyframe (relative disparity; any resolution, same aspect). */
  raw: RawDepth;
  /** Seconds since capture start. */
  time: number;
}

/**
 * How raw network depth maps to metres for one keyframe:  z = 1 / (a·raw + b), then multiplied by a smooth
 * correction `grid` (gw×gh values, bilinear over the image, 1 = no change) that absorbs the network's
 * low-frequency bending so neighbouring views agree to the centimetre.
 */
export interface DepthFit {
  a: number;
  b: number;
  grid?: { gw: number; gh: number; data: Float32Array };
}

export interface WalkSolution {
  /** One per input keyframe; null when the keyframe could not be registered (blur, no texture) and must be skipped. */
  poses: (Pose | null)[];
  depth: (DepthFit | null)[];
  /** Triangulated/optimised landmark positions (xyz interleaved), world frame — for debugging and previews. */
  landmarks: Float32Array;
  /** Estimated height of the camera above the floor at the first registered keyframe (sets metric scale). */
  cameraHeight: number;
  stats: {
    registered: number;
    /** RMS reprojection error of landmarks, tracking-image pixels. */
    reprojRms: number;
    /** RMS disagreement between fitted depth maps and landmarks, relative (0.02 = 2%). */
    depthRms: number;
    loopClosures: number;
    /** 0..1 overall confidence the result is usable. */
    confidence: number;
    warnings: string[];
  };
}

/* ------------------------------- fusion ------------------------------- */

/** One registered view handed to the fuser. */
export interface FuseView {
  color: RgbaImage;
  /** Intrinsics for `color`'s size. */
  intrinsics: Intrinsics;
  raw: RawDepth;
  depth: DepthFit;
  pose: Pose;
}

/**
 * Oriented surface splats. Each is a small disc (position, normal, radius) with a colour; rendered with
 * Gaussian falloff and blended, they form a continuous photo-textured surface.
 */
export interface SurfelCloud {
  count: number;
  /** xyz interleaved, metres, world frame. */
  positions: Float32Array;
  /** Unit normals as signed bytes (x,y,z)·127. */
  normals: Int8Array;
  /** Disc radius in metres. */
  radii: Float32Array;
  /** rgb interleaved 0..255 (sRGB). */
  colors: Uint8Array;
}

export interface TriMesh {
  positions: Float32Array;
  indices: Uint32Array;
  /** rgb per vertex 0..255. */
  colors: Uint8Array;
}

export interface WalkModel {
  surfels: SurfelCloud;
  /** Watertight-ish surface for measuring, collisions and the floor plan (coarser than the surfels). */
  mesh: TriMesh;
  bounds: { min: Vec3; max: Vec3 };
  floorPolygon: [number, number][];
  ceilingHeight: number;
  dimensions: { width: number; length: number; height: number };
  wallAngle: number;
}

export type { GrayImage, Intrinsics, RawDepth, RgbaImage, Vec3 };
