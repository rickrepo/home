export { detectCapabilities, type Capabilities } from './capabilities';
export {
  CameraSession, classifyLens, lensesFromDevices, intrinsicsFromFocal35, fovFromIntrinsics, describeCameraError, FOCAL35,
  type LensInfo, type CameraState, type CameraStartOptions, type StillCapture,
} from './camera';
export {
  MotionSensor, attitudeFromEuler, attitudeFromQuaternion, attitudeFromDeviceMatrix, deviceMatrixFromEuler,
  deviceMatrixFromQuaternion, viewAngles, rotationAngleBetween, getScreenAngle,
  type Attitude, type MotionSensorOptions,
} from './motion';
export { extractVideoFrames, grabVideoFrameAt, type ExtractedFrame, type ExtractOptions } from './video';
export { ScanGuide, wrapAngle, type ScanTarget, type ScanHint, type ScanGuideOptions, type ScanGuidance } from './scanGuide';
export { keepAwake } from './wakeLock';
export { pickRecorderMimeType, detectPlatform, videoToBitmap } from './util';
