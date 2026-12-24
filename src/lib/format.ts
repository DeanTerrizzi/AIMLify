/** Rounding turns a tiny negative number into "-0.00"; show a plain zero instead. */
const unsignedZero = (s: string) => s.replace(/^-(?=[0.,]*$)/, '');

export function fmt(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return x > 0 ? '∞' : x < 0 ? '−∞' : '—';
  return unsignedZero(x.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }));
}

/** Fraction -> percent string: 0.1234 -> "12.34%". */
export function pct(x: number, digits = 1): string {
  if (!Number.isFinite(x)) return '—';
  return `${unsignedZero((x * 100).toFixed(digits))}%`;
}

export function money(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return '—';
  const s = Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return `${x < 0 ? '−' : ''}$${s}`;
}

export function signed(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return '—';
  const size = Math.abs(x).toFixed(digits);
  return `${Number(size) === 0 ? '' : x > 0 ? '+' : '−'}${size}`;
}

/** Compact axis labels: 1,200 -> "1.2K". */
export function compact(x: number): string {
  const a = Math.abs(x);
  if (a >= 1e9) return `${(x / 1e9).toFixed(a >= 1e10 ? 0 : 1)}B`;
  if (a >= 1e6) return `${(x / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`;
  if (a >= 1e4) return `${(x / 1e3).toFixed(a >= 1e5 ? 0 : 1)}K`;
  return niceNumber(x);
}

/** Format a tick value without trailing noise (0.30000000004 -> "0.3"). */
export function niceNumber(x: number): string {
  if (x === 0) return '0';
  const a = Math.abs(x);
  if (a >= 1000) return Math.round(x).toLocaleString('en-US');
  if (a >= 1) return String(parseFloat(x.toFixed(2)));
  if (a >= 0.01) return String(parseFloat(x.toFixed(3)));
  return x.toExponential(1);
}

export function plural(n: number, word: string, pluralWord = `${word}s`): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? word : pluralWord}`;
}

export function duration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

/** A countdown as m:ss (never negative). */
export function formatClock(ms: number): string {
  const s = Math.max(0, Math.ceil(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
