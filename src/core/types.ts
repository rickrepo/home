/**
 * Shared contracts for Restage. Every module (ml, imaging, geometry, capture,
 * app) talks through these types. Keep this file dependency-free.
 *
 * CONVENTIONS
 * - Images: row-major, origin top-left, x right, y down. Pixel centre of (i,j) is (i+0.5, j+0.5).
 * - Camera frame (OpenCV style): +X right, +Y down, +Z forward (optical axis).
 *   A pixel (u,v) with z-depth z unprojects to  P_cam = z * ((u-cx)/fx, (v-cy)/fy, 1).
 * - "Depth" always means z-depth along the optical axis in metres (NOT ray length).
 * - World frame: gravity aligned, +Y up, floor is the plane y = 0, right-handed.
 *   The camera sits at (0, cameraHeight, 0) for a single-photo scene.
 * - `upCam` is the unit world-up vector expressed in the camera frame
 *   (for a level phone held upright in portrait/landscape, upCam ≈ (0,-1,0)).
 * - Masks/alpha: Uint8Array, 0..255, same size as the image they refer to unless stated.
 * - Lengths are metres everywhere internally; UI converts to in/cm.
 */

export interface Size { width: number; height: number }
export type Vec3 = [number, number, number];
export interface Rect { x: number; y: number; width: number; height: number }

/** Pinhole intrinsics, in pixels of an image `width`×`height`. */
export interface Intrinsics extends Size { fx: number; fy: number; cx: number; cy: number }

/** Single-channel float image. */
export interface FloatImage extends Size { data: Float32Array }
/** Single-channel 8-bit image (mask / alpha). */
export interface GrayImage extends Size { data: Uint8Array }
/** RGBA 8-bit image (same layout as ImageData, but structured-cloneable anywhere). */
export interface RgbaImage extends Size { data: Uint8ClampedArray }

/**
 * Raw output of a monocular depth network.
 * - 'relative-disparity': affine-invariant inverse depth (Depth Anything V2). Larger = closer.
 *    metric z = 1 / (a * raw + b)
 * - 'metric': z in metres up to a global scale error.   metric z = a * raw   (b unused)
 */
export type DepthKind = 'relative-disparity' | 'metric';
export interface RawDepth extends FloatImage { kind: DepthKind }

/** Maps raw network output to metric z-depth. See DepthKind. */
export interface DepthCalibration {
  kind: DepthKind;
  a: number;
  b: number;
  /** Unit world-up in camera frame used / refined by the solve. */
  upCam: Vec3;
  /** Height of the camera centre above the floor plane, metres. */
  cameraHeight: number;
  /** 0..1 fraction of candidate floor pixels that agree with the plane. */
  floorConfidence: number;
  /** How metric scale was fixed. */
  scaleSource: 'assumed-height' | 'user-height' | 'reference-measurement' | 'metric-model';
}

/** A user supplied rough measurement: the 3D distance between two image points. */
export interface ReferenceMeasurement {
  /** Pixel coords in the full image. */
  p0: [number, number];
  p1: [number, number];
  /** True distance in metres. */
  length: number;
}

/** A plane n·P + d = 0 (unit n) in whichever frame is stated by the owner. */
export interface Plane { n: Vec3; d: number }

/* ------------------------------------------------------------------ */
/* Persistent domain model                                             */
/* ------------------------------------------------------------------ */

/** One captured still with everything needed to treat it as a 2.5D scene. */
export interface Frame {
  id: string;
  /** Encoded full resolution image (jpeg/webp). */
  image: Blob;
  width: number;
  height: number;
  intrinsics: Intrinsics;
  /** World-up in camera frame from device sensors at capture time, if available. */
  sensorUpCam?: Vec3;
  /** Camera-to-world rotation (row-major 3x3) from device sensors, if available (yaw is arbitrary but consistent within a scan). */
  sensorRotation?: number[];
  rawDepth?: RawDepth;
  calibration?: DepthCalibration;
  capturedAt: number;
}

/** One view of an object lifted out of a photo/video frame. Rendered as an upright quad standing on the floor. */
export interface ArtifactView {
  /** PNG with alpha, cropped to the object's bbox (+padding). */
  cutout: Blob;
  width: number;
  height: number;
  /**
   * Real-world size of the WHOLE cutout quad (padding included) in metres, and how far above the quad's
   * bottom edge the floor contact line is. Derived by intersecting the cutout's corner rays with the
   * upright plane through the object's floor contact, so re-placing an object where it was lifted is pixel-consistent.
   */
  metric: { width: number; height: number; groundOffset: number };
  /** Camera elevation when captured: angle (radians) the optical axis points below horizontal. */
  pitch: number;
  /** Mean linear RGB (0..1) of the source frame — an illumination proxy used for lighting match. */
  sourceLight?: Vec3;
}

/** A piece of furniture / object in the library. */
export interface Artifact {
  id: string;
  name: string;
  /** Real-world size in metres: width (left-right as seen), height (up), depth (front-back). */
  size: { width: number; height: number; depth: number };
  /** True when the user typed the measurement rather than us estimating it. */
  sizeIsMeasured: boolean;
  views: ArtifactView[];
  source: 'room' | 'store';
  createdAt: number;
}

/** An object removed from the base photo (hidden + background reconstructed). */
export interface Removal {
  id: string;
  /** Region of the base image this patch covers. */
  rect: Rect;
  /** Alpha mask of the removed object within rect (rect size). */
  mask: GrayImage;
  /** Inpainted RGBA patch (rect size). */
  patch: Blob;
  /** Replacement raw-calibrated metric depth for the rect (rect size or lower res). */
  depth: FloatImage;
  /** Where the removed object stood on the floor (world), and its metric size — used for "replace with…". */
  footprint?: { position: Vec3; size: { width: number; height: number; depth: number } };
  /** If the removed object was also lifted into the library. */
  artifactId?: string;
}

/** An artifact placed in a scene. */
export interface Placement {
  id: string;
  artifactId: string;
  viewIndex: number;
  /** World position of the object's ground contact centre (y = 0 when standing on the floor). */
  position: Vec3;
  /** Extra rotation about world up, radians, on top of "face the camera". */
  yaw: number;
  /** Uniform user scale multiplier on top of true metric size (1 = true to size). */
  scale: number;
  flipped: boolean;
  matchLighting: boolean;
}

/** One alternative design of a scene. Switching variants is instant. */
export interface Variant {
  id: string;
  name: string;
  removals: Removal[];
  placements: Placement[];
}

export interface Scene {
  id: string;
  name: string;
  roomId?: string;
  frame: Frame;
  references: ReferenceMeasurement[];
  variants: Variant[];
  activeVariant: number;
  thumbnail?: Blob;
  createdAt: number;
  updatedAt: number;
}

/** Result of a guided room scan. */
export interface RoomModel {
  id: string;
  name: string;
  /** Interleaved xyz, world frame (floor y=0, scanner at x=z=0). */
  points: Float32Array;
  /** Interleaved rgb 0..255, one per point. */
  colors: Uint8Array;
  /** Floor outline polygon in world XZ, metres, counter-clockwise. */
  floorPolygon: [number, number][];
  ceilingHeight: number;
  /** Axis-aligned extents after rotating the room to its dominant wall direction. */
  dimensions: { width: number; length: number; height: number };
  /** Rotation about Y (radians) that aligns the dominant wall direction to world X. */
  wallAngle: number;
  frameIds: string[];
  createdAt: number;
  /** Walk-through scans (v2): the fused surface model, where each captured view stood, and how well the solve went. */
  model?: import('./walk').WalkModel;
  views?: { frameId: string; pose: import('./walk').Pose; /** Small JPEG data URL. */ thumb?: string }[];
  quality?: { registered: number; total: number; reprojRms: number; depthRms: number; loopClosures: number; confidence: number; warnings: string[] };
}
