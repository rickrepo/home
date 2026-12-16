import { describe, expect, it } from 'vitest';
import { attitudeFromEuler, type Attitude } from './motion';
import { ScanGuide, wrapAngle } from './scanGuide';
import { classifyLens, intrinsicsFromFocal35, lensesFromDevices, fovFromIntrinsics } from './camera';

const D = Math.PI / 180;
/** Upright portrait phone turned right by yaw (rad) and pitched up by pitch (rad). */
function att(yaw: number, pitch: number, t: number, speed = 0): Attitude {
  const { upCam, rotation } = attitudeFromEuler(-yaw / D, 90 + pitch / D, 0, 0);
  return { upCam, rotation, angularSpeed: speed, timestamp: t };
}

describe('ScanGuide', () => {
  const hfov = 53 * D, vfov = 67 * D;

  it('builds three rings with enough overlap', () => {
    const g = new ScanGuide(hfov, vfov);
    const pitches = [...new Set(g.targets.map((t) => +t.pitch.toFixed(6)))];
    expect(pitches.length).toBe(3);
    expect(pitches[0]).toBe(0);
    expect(pitches[1]).toBeLessThan(0);
    expect(pitches[2]).toBeGreaterThan(0);
    const horizon = g.targets.filter((t) => t.pitch === 0);
    const step = (2 * Math.PI) / horizon.length;
    expect(step).toBeLessThanOrEqual(hfov * 0.65 + 1e-9);
    expect(horizon.length).toBe(11);
    expect(g.coverage).toBe(0);
  });

  it('reports current yaw/pitch relative to the first attitude, positive = right / up', () => {
    const g = new ScanGuide(hfov, vfov);
    expect(g.update(att(1.0, 0, 0, 1)).current.yaw).toBeCloseTo(0, 9);
    const r = g.update(att(1.3, 0.2, 10, 1));
    expect(r.current.yaw).toBeCloseTo(0.3, 9);
    expect(r.current.pitch).toBeCloseTo(0.2, 9);
  });

  it('needs ≥150 ms of steadiness on target before capturing', () => {
    const g = new ScanGuide(hfov, vfov);
    let r = g.update(att(0, 0, 0, 0.5));
    expect(r.hint).toBe('hold-steady');
    expect(r.shouldCapture).toBeNull();
    r = g.update(att(0, 0, 50, 0.01));
    expect(r.shouldCapture).toBeNull();
    r = g.update(att(0, 0, 150, 0.01));
    expect(r.shouldCapture).toBeNull();          // only 100 ms steady
    r = g.update(att(0, 0, 180, 0.5));           // shake resets
    r = g.update(att(0, 0, 200, 0.01));
    r = g.update(att(0, 0, 349, 0.01));
    expect(r.shouldCapture).toBeNull();
    r = g.update(att(0, 0, 351, 0.01));
    expect(r.hint).toBe('capturing');
    expect(r.shouldCapture).toBe(g.targets[0]);
    g.markCaptured(r.shouldCapture!);
    r = g.update(att(0, 0, 360, 0.01));
    expect(r.shouldCapture).toBeNull();
    expect(['turn-left', 'turn-right']).toContain(r.hint);
  });

  it('gives direction hints', () => {
    const g = new ScanGuide(hfov, vfov);
    g.update(att(0, 0, 0, 1));
    for (const t of g.targets) if (t.pitch === 0 && !(Math.abs(t.yaw - (2 * Math.PI) / 11) < 1e-6)) t.captured = true;
    expect(g.update(att(0.05, 0, 1, 1)).hint).toBe('turn-right');
    expect(g.update(att(1.2, 0, 2, 1)).hint).toBe('turn-left');
    for (const t of g.targets) if (t.pitch === 0) t.captured = true;
    const r = g.update(att(0, 0, 3, 1));
    expect(r.next!.pitch).toBeLessThan(0);
    expect(r.hint).toBe('tilt-down');
    for (const t of g.targets) if (t.pitch < 0) t.captured = true;
    expect(g.update(att(0, 0, 4, 1)).hint).toBe('tilt-up');
  });

  it('a simulated user following the hints reaches 100 % coverage', () => {
    const g = new ScanGuide(hfov, vfov);
    let yaw = 2.5, pitch = 0.1, t = 0, shots = 0;
    const yaw0 = yaw;
    for (let i = 0; i < 20000 && g.coverage < 1; i++) {
      t += 16;
      const r = g.update(att(yaw, pitch, t, 0));
      if (r.shouldCapture) { g.markCaptured(r.shouldCapture); shots++; continue; }
      if (r.hint === 'done') break;
      // move towards `next` at ≤ 1.5°/frame, reporting the matching angular speed
      const n = r.next!;
      const dy = wrapAngle(n.yaw - r.current.yaw), dp = n.pitch - r.current.pitch;
      const stepMax = 1.5 * D;
      const sy = Math.max(-stepMax, Math.min(stepMax, dy)), sp = Math.max(-stepMax, Math.min(stepMax, dp));
      if (dy > 0.2) expect(['turn-right', 'tilt-up', 'tilt-down']).toContain(r.hint);
      yaw += sy; pitch += sp;
      const speed = Math.hypot(sy, sp) / 0.016;
      g.update(att(yaw, pitch, t + 1, speed));
    }
    expect(g.coverage).toBe(1);
    expect(shots).toBe(g.targets.length);
    expect(g.update(att(yaw, pitch, t + 100, 0)).hint).toBe('done');
    expect(Number.isFinite(yaw0)).toBe(true);
  });
});

describe('lens classification', () => {
  it('iOS labels', () => {
    expect(classifyLens('Back Camera')).toMatchObject({ rear: true, kind: 'wide', virtual: false });
    expect(classifyLens('Back Ultra Wide Camera')).toMatchObject({ rear: true, kind: 'ultrawide' });
    expect(classifyLens('Back Telephoto Camera')).toMatchObject({ rear: true, kind: 'tele' });
    expect(classifyLens('Back Dual Wide Camera')).toMatchObject({ rear: true, kind: 'wide', virtual: true });
    expect(classifyLens('Back Triple Camera')).toMatchObject({ rear: true, kind: 'wide', virtual: true });
    expect(classifyLens('Front Camera')).toMatchObject({ rear: false, front: true });
    expect(classifyLens('Front TrueDepth Camera')).toMatchObject({ rear: false, front: true });
    const l = lensesFromDevices(['Front Camera', 'Back Triple Camera', 'Back Ultra Wide Camera', 'Back Camera', 'Back Telephoto Camera']
      .map((label, i) => ({ kind: 'videoinput', deviceId: 'd' + i, label })));
    expect(l.map((x) => x.label)).toEqual(['Back Camera', 'Back Triple Camera', 'Back Ultra Wide Camera', 'Back Telephoto Camera']);
  });
  it('Android labels: lowest back index is the main camera', () => {
    const l = lensesFromDevices([
      { kind: 'videoinput', deviceId: 'a', label: 'camera2 1, facing front' },
      { kind: 'videoinput', deviceId: 'b', label: 'camera2 3, facing back' },
      { kind: 'videoinput', deviceId: 'c', label: 'camera2 0, facing back' },
      { kind: 'audioinput', deviceId: 'm', label: 'mic' },
    ]);
    expect(l.map((x) => x.deviceId)).toEqual(['c', 'b']);
    expect(l[0].kind).toBe('wide');
    expect(l[1].kind).toBe('unknown');
  });
  it('desktop webcams are offered when nothing is labelled as rear', () => {
    const l = lensesFromDevices([{ kind: 'videoinput', deviceId: 'x', label: 'fake_device_0' }]);
    expect(l.length).toBe(1);
  });
});

describe('intrinsicsFromFocal35', () => {
  it('4:3 uses the image diagonal', () => {
    const k = intrinsicsFromFocal35(26, 4032, 3024);
    expect(k.fx).toBeCloseTo((26 / 43.27) * 5040, 6);
    expect(k.cx).toBe(2016); expect(k.cy).toBe(1512);
    expect(fovFromIntrinsics(k).hfov / D).toBeGreaterThan(65);
  });
  it('16:9 is a crop of the 4:3 frame: same horizontal fov as 4:3 of equal width, in either orientation', () => {
    const a = intrinsicsFromFocal35(26, 1920, 1080), b = intrinsicsFromFocal35(26, 1920, 1440), c = intrinsicsFromFocal35(26, 1080, 1920);
    expect(a.fx).toBeCloseTo(b.fx, 9);
    expect(c.fx).toBeCloseTo(a.fx, 9);
    expect(a.fx).toBeCloseTo((26 / 43.27) * 2400, 6);
  });
  it('zoom multiplies the focal length', () => {
    expect(intrinsicsFromFocal35(26, 1920, 1080, 2).fx).toBeCloseTo(2 * intrinsicsFromFocal35(26, 1920, 1080).fx, 9);
  });
});
