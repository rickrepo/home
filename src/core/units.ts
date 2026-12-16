export type UnitSystem = 'imperial' | 'metric';
export const IN = 0.0254;

export function formatLength(m: number, units: UnitSystem): string {
  if (!isFinite(m)) return '—';
  if (units === 'metric') return m >= 1 ? `${m.toFixed(2)} m` : `${Math.round(m * 100)} cm`;
  const inches = m / IN;
  if (inches < 24) return `${inches.toFixed(1)}″`;
  const ft = Math.floor(inches / 12);
  const rem = Math.round(inches - ft * 12);
  return rem === 12 ? `${ft + 1}′ 0″` : `${ft}′ ${rem}″`;
}

/** Parses "84", "84in", "7ft 2in", `7' 2"`, "2.1m", "210cm". Bare numbers use the unit system default (in / cm). */
export function parseLength(text: string, units: UnitSystem): number | null {
  const s = text.trim().toLowerCase().replace(/[″”]/g, '"').replace(/[′’]/g, "'");
  if (!s) return null;
  let m = s.match(/^(\d+(?:\.\d+)?)\s*(?:'|ft|feet|foot)\s*(?:(\d+(?:\.\d+)?)\s*(?:"|in|inch|inches)?)?$/);
  if (m) return (parseFloat(m[1]) * 12 + (m[2] ? parseFloat(m[2]) : 0)) * IN;
  m = s.match(/^(\d+(?:\.\d+)?)\s*("|in|inch|inches|cm|mm|m|meters?|metres?)?$/);
  if (!m) return null;
  const v = parseFloat(m[1]);
  const u = m[2];
  if (!u) return units === 'imperial' ? v * IN : v / 100;
  if (u === '"' || u.startsWith('in')) return v * IN;
  if (u === 'cm') return v / 100;
  if (u === 'mm') return v / 1000;
  return v;
}

export const uid = () =>
  (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));
