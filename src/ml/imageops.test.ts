import { describe, expect, it } from 'vitest';
import { candidateStats, clipAlphaToBox, fitSize, selectCandidate, upsampleLogitsToAlpha } from './imageops';

describe('fitSize', () => {
  it('fits the long side and keeps aspect on multiples of 14', () => {
    expect(fitSize(1500, 1000, 518, 'long', 14)).toEqual({ width: 518, height: 350 });
    expect(fitSize(1000, 1500, 518, 'long', 14)).toEqual({ width: 350, height: 518 });
    expect(fitSize(1500, 1000, 518, 'short', 14)).toEqual({ width: 784, height: 518 });
  });
});

describe('upsampleLogitsToAlpha', () => {
  it('is soft at edges, saturated inside, zero far away, and ignores the padded area', () => {
    const sw = 16, sh = 16;
    const src = new Float32Array(sw * sh).fill(-20);
    for (let y = 2; y < 6; y++) for (let x = 2; x < 6; x++) src[y * sw + x] = 20;
    for (let y = 8; y < 16; y++) for (let x = 0; x < 16; x++) src[y * sw + x] = 20; // padding rows
    const out = upsampleLogitsToAlpha(src, sw, sh, 16, 8, 160, 80);
    expect(out.length).toBe(160 * 80);
    expect(out[40 * 160 + 40]).toBe(255); // cell (4,4)
    expect(out[40 * 160 + 120]).toBe(0);
    expect(out[79 * 160 + 120]).toBe(0); // bottom rows must not see the padding
    const edge = out[40 * 160 + 20]; // boundary between cells 1 and 2
    expect(edge).toBeGreaterThan(20);
    expect(edge).toBeLessThan(235);
  });
  it('honours the candidate offset', () => {
    const src = new Float32Array(2 * 4 * 4).fill(-20);
    src.fill(20, 16);
    expect(upsampleLogitsToAlpha(src, 4, 4, 4, 4, 8, 8, 0).every((v) => v === 0)).toBe(true);
    expect(upsampleLogitsToAlpha(src, 4, 4, 4, 4, 8, 8, 16).every((v) => v === 255)).toBe(true);
  });
});

const mk = (score: number, area: number, violations = 0) =>
  ({ score, area, violations, bbox: [0, 0, 1, 1] as [number, number, number, number] });
const opts = { singlePositiveTap: true, maxSingleTapArea: 0.6, singleTapScoreMargin: 0.05, multiPromptScoreMargin: 0.15 };

describe('selectCandidate', () => {
  it('single tap: clearly best score wins', () => {
    expect(selectCandidate([mk(0.78, 0.044), mk(0.76, 0.031), mk(0.94, 0.019)], opts)).toBe(2);
  });
  it('single tap: prefers the larger mask when scores are close', () => {
    expect(selectCandidate([mk(0.88, 0.016), mk(0.86, 0.008), mk(0.9, 0.004)], opts)).toBe(0);
  });
  it('single tap: never the whole scene', () => {
    expect(selectCandidate([mk(0.99, 0.8), mk(0.8, 0.1), mk(0.7, 0.01)], opts)).toBe(1);
  });
  it('multi prompt: respects points, then prefers larger within the margin', () => {
    const o = { ...opts, singlePositiveTap: false };
    expect(selectCandidate([mk(0.63, 0.039, 0.5), mk(0.67, 0.013), mk(0.8, 0.003)], o)).toBe(1);
    expect(selectCandidate([mk(0.95, 0.039, 0.5), mk(0.5, 0.013), mk(0.8, 0.003)], o)).toBe(2);
  });
  it('box: best extent match', () => {
    const s = [
      { score: 0.9, area: 0.5, violations: 0, bbox: [0, 0, 100, 100] as [number, number, number, number] },
      { score: 0.7, area: 0.1, violations: 0, bbox: [10, 10, 29, 29] as [number, number, number, number] },
    ];
    expect(selectCandidate(s, { ...opts, singlePositiveTap: false, box: [10, 10, 30, 30] })).toBe(1);
  });
});

describe('candidateStats', () => {
  it('computes area, bbox and point violations', () => {
    const l = new Float32Array(16).fill(-1);
    l[5] = l[6] = 1; // (1,1), (2,1)
    const [s] = candidateStats(l, 1, 4, 4, 4, 4, [0.5], [{ x: 1.5, y: 1.5, label: 1 }, { x: 2.5, y: 1.5, label: 0 }]);
    expect(s.area).toBeCloseTo(2 / 16);
    expect(s.bbox).toEqual([1, 1, 2, 1]);
    expect(s.violations).toBe(0.5);
  });
});

describe('clipAlphaToBox', () => {
  it('zeroes outside, keeps inside', () => {
    const a = new Uint8Array(100).fill(255);
    clipAlphaToBox(a, 10, 10, { x: 3, y: 3, width: 4, height: 4 }, 1);
    expect(a[0]).toBe(0);
    expect(a[5 * 10 + 5]).toBe(255);
    expect(a[5 * 10 + 9]).toBe(0);
  });
});
