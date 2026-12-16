import type { ComponentChildren } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import type { Frame, GrayImage } from '../core/types';
import type { SegPoint } from '../ml/client';
import { formatLength, parseLength } from '../core/units';
import { maskToOverlay } from './img';
import { prepareSelection, selectAt } from './pipeline';
import { getState, toast, useApp } from './state';

export const Icon = ({ d, size = 22 }: { d: string; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
);
export const I = {
  back: 'M15 5l-7 7 7 7',
  plus: 'M12 5v14M5 12h14',
  camera: 'M4 8h3l2-3h6l2 3h3v11H4zM12 17a3.5 3.5 0 100-7 3.5 3.5 0 000 7z',
  image: 'M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M9 9.5a1 1 0 100-2 1 1 0 000 2z',
  video: 'M4 7h11v10H4zM15 10l5-3v10l-5-3',
  cube: 'M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5',
  sofa: 'M5 11V8a2 2 0 012-2h10a2 2 0 012 2v3M3 12a2 2 0 014 0v3h10v-3a2 2 0 014 0v5H3zM6 17v2M18 17v2',
  wand: 'M5 19L16 8M14 6l4 4M18 3v3M19.5 4.5h-3M7 4v2M8 5H6M19 13v2M20 14h-2',
  ruler: 'M3 16L16 3l5 5L8 21zM7 12l2 2M10 9l2 2M13 6l2 2',
  trash: 'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13',
  flip: 'M12 3v18M8 7l-5 5 5 5zM16 7l5 5-5 5z',
  copy: 'M9 9h11v11H9zM5 15H4V4h11v1',
  sun: 'M12 16a4 4 0 100-8 4 4 0 000 8zM12 2v2M12 20v2M4 12H2M22 12h-2M5 5l1.5 1.5M17.5 17.5L19 19M5 19l1.5-1.5M17.5 6.5L19 5',
  share: 'M12 15V3M8 7l4-4 4 4M5 12v8h14v-8',
  undo: 'M9 7L4 12l5 5M4 12h10a6 6 0 010 12',
  eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 15a3 3 0 100-6 3 3 0 000 6z',
  check: 'M5 12l5 5 9-11',
  x: 'M6 6l12 12M18 6L6 18',
  bolt: 'M13 2L5 14h6l-1 8 8-12h-6z',
  settings: 'M12 15a3 3 0 100-6 3 3 0 000 6zM19 12a7 7 0 00-.1-1.3l2-1.5-2-3.4-2.3 1a7 7 0 00-2.3-1.3L14 3h-4l-.4 2.5a7 7 0 00-2.2 1.3l-2.4-1-2 3.4 2 1.5a7 7 0 000 2.6l-2 1.5 2 3.4 2.4-1a7 7 0 002.2 1.3L10 21h4l.3-2.5a7 7 0 002.3-1.3l2.3 1 2-3.4-2-1.5c.1-.4.1-.9.1-1.3z',
  scan: 'M4 8V5h3M20 8V5h-3M4 16v3h3M20 16v3h-3M3 12h18',
  swap: 'M7 4L3 8l4 4M3 8h14M17 20l4-4-4-4M21 16H7',
  up: 'M12 19V5M6 11l6-6 6 6',
  move: 'M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3',
};

export function Btn(p: { icon?: string; label?: string; onClick?: (e: MouseEvent) => void; kind?: 'primary' | 'ghost' | 'danger' | 'plain'; active?: boolean; disabled?: boolean; title?: string; small?: boolean; children?: ComponentChildren }) {
  return (
    <button class={`btn ${p.kind ?? 'plain'} ${p.active ? 'active' : ''} ${p.small ? 'small' : ''} ${p.label ? '' : 'icon-only'}`} onClick={p.onClick} disabled={p.disabled} title={p.title ?? p.label} aria-label={p.title ?? p.label}>
      {p.icon && <Icon d={p.icon} size={p.small ? 18 : 22} />}
      {p.label && <span>{p.label}</span>}
      {p.children}
    </button>
  );
}

export function Sheet(p: { title?: string; onClose: () => void; children: ComponentChildren }) {
  return (
    <div class="sheet-backdrop" onClick={(e) => e.target === e.currentTarget && p.onClose()}>
      <div class="sheet" role="dialog" aria-label={p.title}>
        <div class="sheet-head">
          <strong>{p.title}</strong>
          <Btn icon={I.x} title="Close" onClick={p.onClose} small />
        </div>
        <div class="sheet-body">{p.children}</div>
      </div>
    </div>
  );
}

/** Text field that edits a length in the user's units. Commits on blur / Enter. */
export function LengthInput(p: { value: number | null; onCommit: (metres: number) => void; placeholder?: string; label?: string }) {
  const { units } = useApp();
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? (p.value != null && isFinite(p.value) ? formatLength(p.value, units) : '');
  const commit = () => {
    if (text == null) return;
    const m = parseLength(text, units);
    setText(null);
    if (m && m > 0.005 && m < 100) p.onCommit(m);
    else if (text.trim()) toast(`Couldn't read "${text}". Try 84in, 7ft 2in, 210cm or 2.1m.`, 'error');
  };
  return (
    <label class="field">
      {p.label && <span>{p.label}</span>}
      <input value={shown} placeholder={p.placeholder ?? (units === 'imperial' ? 'e.g. 84in' : 'e.g. 210cm')} inputMode="text" enterkeyhint="done"
        onFocus={(e) => (e.currentTarget as HTMLInputElement).select()}
        onInput={(e) => setText((e.currentTarget as HTMLInputElement).value)}
        onBlur={commit} onKeyDown={(e) => e.key === 'Enter' && (e.currentTarget as HTMLInputElement).blur()} />
    </label>
  );
}

export const fmt = (m: number) => formatLength(m, getState().units);
export const fmtSize = (s: { width: number; height: number; depth: number }) => `${fmt(s.width)} W × ${fmt(s.height)} H × ${fmt(s.depth)} D`;

/* --------------------------- tap-to-select --------------------------- */

export interface Picker {
  mask: GrayImage | null;
  points: SegPoint[];
  ready: boolean;
  working: boolean;
  tap: (u: number, v: number, label?: 0 | 1) => void;
  undo: () => void;
  reset: () => void;
  /** Step to the next larger (+1) / smaller (-1) interpretation of the taps (part ↔ whole object ↔ group). */
  resize: (dir: 1 | -1) => void;
}

/** SAM-backed object selection on a frame: first tap picks, more taps add (+) or carve away (−). */
export function usePicker(frame: Frame | null, enabled: boolean): Picker {
  const [mask, setMask] = useState<GrayImage | null>(null);
  const [points, setPoints] = useState<SegPoint[]>([]);
  const [ready, setReady] = useState(false);
  const [working, setWorking] = useState(false);
  const gen = useRef(0);
  const size = useRef(0);

  useEffect(() => {
    setMask(null); setPoints([]); setReady(false); size.current = 0;
    if (!frame || !enabled) return;
    let live = true;
    prepareSelection(frame).then(() => live && setReady(true)).catch((e) => { console.error(e); live && toast(`Selection model failed: ${e.message ?? e}`, 'error'); });
    return () => { live = false; };
  }, [frame?.id, enabled]);

  const run = (pts: SegPoint[], step = 0) => {
    size.current = step;
    setPoints(pts);
    const g = ++gen.current;
    if (!frame || !pts.length) { setMask(null); setWorking(false); return; }
    setWorking(true);
    selectAt(frame, pts, step)
      .then((m) => { if (g === gen.current) setMask(m); })
      .catch((e) => toast(`Selection failed: ${e.message ?? e}`, 'error'))
      .finally(() => g === gen.current && setWorking(false));
  };
  return {
    mask, points, ready, working,
    tap: (u, v, label = 1) => run([...points, { x: u, y: v, label }]),
    undo: () => run(points.slice(0, -1)),
    reset: () => run([]),
    resize: (dir) => points.length && run(points, Math.max(-2, Math.min(2, size.current + dir))),
  };
}

/** Canvas that shows the current selection mask + tap markers, stretched over the image. */
export function MaskOverlay({ picker, width, height }: { picker: Picker; width: number; height: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    c.width = width; c.height = height;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, width, height);
    if (picker.mask) ctx.drawImage(maskToOverlay(picker.mask), 0, 0, width, height);
    const r = Math.max(6, Math.max(width, height) / 140);
    for (const p of picker.points) {
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = p.label ? '#22c55e' : '#ef4444'; ctx.fill();
      ctx.lineWidth = r / 3; ctx.strokeStyle = '#fff'; ctx.stroke();
    }
  }, [picker.mask, picker.points, width, height]);
  return <canvas ref={ref} class="mask-overlay" />;
}
