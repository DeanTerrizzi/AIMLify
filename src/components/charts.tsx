/**
 * Lightweight SVG charting for the labs.
 * Conventions: categorical colours in fixed order (SERIES), 2px lines, hairline solid grid,
 * legend whenever there are two or more series, crosshair tooltip that snaps to the data.
 */
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { niceNumber } from '@/lib/format';
import { useMeasure } from '@/lib/hooks';
import { cn } from '@/lib/util';

export const SERIES = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)', 'var(--series-4)', 'var(--series-5)', 'var(--series-6)', 'var(--series-7)', 'var(--series-8)'];
export const C = {
  blue: SERIES[0],
  orange: SERIES[1],
  aqua: SERIES[2],
  yellow: SERIES[3],
  magenta: SERIES[4],
  green: SERIES[5],
  violet: SERIES[6],
  red: SERIES[7],
  muted: 'var(--am-faint)',
  ink: 'var(--am-ink)',
};

export function useSafeId(prefix = 'am'): string {
  return `${prefix}${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`;
}

export interface Scales {
  x(v: number): number;
  y(v: number): number;
  invX(px: number): number;
  invY(px: number): number;
  w: number;
  h: number;
  xDomain: [number, number];
  yDomain: [number, number];
}

const E10 = Math.sqrt(50);
const E5 = Math.sqrt(10);
const E2 = Math.sqrt(2);

export function tickStep(lo: number, hi: number, count: number): number {
  const step0 = Math.abs(hi - lo) / Math.max(1, count);
  let step = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / step;
  if (err >= E10) step *= 10;
  else if (err >= E5) step *= 5;
  else if (err >= E2) step *= 2;
  return step;
}

export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo) || !Number.isFinite(lo) || !Number.isFinite(hi)) return [lo];
  const step = tickStep(lo, hi, count);
  const start = Math.ceil(lo / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let i = 0; i < 100; i++) {
    const v = start + i * step;
    if (v > hi + step * 1e-9) break;
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : parseFloat(v.toPrecision(12)));
  }
  return ticks;
}

/** [min, max] of values with fractional padding. */
export function extent(values: Iterable<number>, pad = 0.06, includeZero = false): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (includeZero) {
    lo = Math.min(lo, 0);
    hi = Math.max(hi, 0);
  }
  if (!Number.isFinite(lo)) return [0, 1];
  if (hi === lo) return [lo - 1, hi + 1];
  const span = hi - lo;
  return [lo - span * pad, hi + span * pad];
}

export interface CrosshairRow {
  label: string;
  value: string;
  color?: string;
}
export interface CrosshairInfo {
  x: number;
  title?: string;
  rows: CrosshairRow[];
}
export interface LegendItem {
  label: string;
  color: string;
  kind?: 'line' | 'box' | 'dot';
  dashed?: boolean;
}

export function Legend({ items, className }: { items: LegendItem[]; className?: string }) {
  return (
    <div className={cn('mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted', className)}>
      {items.map((it) => (
        <span key={it.label} className="inline-flex items-center gap-1.5">
          {it.kind === 'box' ? (
            <span className="h-2.5 w-2.5 rounded-[3px]" style={{ background: it.color }} />
          ) : it.kind === 'dot' ? (
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: it.color }} />
          ) : (
            <svg width="18" height="6" aria-hidden="true">
              <line x1="1" x2="17" y1="3" y2="3" stroke={it.color} strokeWidth="2.2" strokeLinecap="round" strokeDasharray={it.dashed ? '4 3' : undefined} />
            </svg>
          )}
          {it.label}
        </span>
      ))}
    </div>
  );
}

export interface PlotProps {
  height?: number;
  xDomain: [number, number];
  yDomain: [number, number];
  xLabel?: string;
  yLabel?: string;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  xTicks?: number;
  yTicks?: number;
  /** Explicit x tick values (overrides xTicks). */
  xTickValues?: number[];
  children?: (s: Scales) => ReactNode;
  /** Return readout for the hovered x (in data units) — the crosshair snaps to info.x. */
  crosshair?: (x: number) => CrosshairInfo | null;
  legend?: LegendItem[];
  className?: string;
  ariaLabel?: string;
  onClickData?: (x: number, y: number) => void;
}

export function Plot({
  height = 280,
  xDomain,
  yDomain,
  xLabel,
  yLabel,
  xFormat = niceNumber,
  yFormat = niceNumber,
  xTicks = 6,
  yTicks = 5,
  xTickValues,
  children,
  crosshair,
  legend,
  className,
  ariaLabel,
  onClickData,
}: PlotProps) {
  const [ref, width] = useMeasure<HTMLDivElement>();
  const clipId = useSafeId('clip');
  const [hover, setHover] = useState<{ left: number; top: number; info: CrosshairInfo } | null>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(hideTimer.current), []);

  const yTickVals = useMemo(() => niceTicks(yDomain[0], yDomain[1], yTicks), [yDomain, yTicks]);
  const xTickVals = useMemo(() => xTickValues ?? niceTicks(xDomain[0], xDomain[1], Math.max(2, Math.min(xTicks, Math.floor(width / 70)))), [xDomain, xTicks, xTickValues, width]);
  const labelChars = Math.max(1, ...yTickVals.map((v) => yFormat(v).length));
  const m = { top: 10, right: 16, bottom: xLabel ? 42 : 26, left: Math.max(34, labelChars * 6.6 + 14 + (yLabel ? 18 : 0)) };
  const w = Math.max(10, width - m.left - m.right);
  const h = Math.max(10, height - m.top - m.bottom);

  const s: Scales = useMemo(() => {
    const [x0, x1] = xDomain;
    const [y0, y1] = yDomain;
    const kx = w / (x1 - x0 || 1);
    const ky = h / (y1 - y0 || 1);
    return {
      x: (v) => (v - x0) * kx,
      y: (v) => h - (v - y0) * ky,
      invX: (px) => x0 + px / kx,
      invY: (py) => y0 + (h - py) / ky,
      w,
      h,
      xDomain,
      yDomain,
    };
  }, [w, h, xDomain, yDomain]);

  const showLegend = legend && legend.length > 1;

  return (
    <div className={cn('relative w-full', className)} ref={ref}>
      {showLegend && <Legend items={legend} />}
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={ariaLabel} className="block overflow-visible">
          <defs>
            <clipPath id={clipId}>
              <rect x={-6} y={-6} width={w + 12} height={h + 12} />
            </clipPath>
          </defs>
          <g transform={`translate(${m.left},${m.top})`}>
            {yTickVals.map((v) => (
              <line key={`g${v}`} x1={0} x2={w} y1={s.y(v)} y2={s.y(v)} stroke="var(--chart-grid)" strokeWidth={1} shapeRendering="crispEdges" />
            ))}
            <line x1={0} x2={w} y1={h} y2={h} stroke="var(--chart-axis)" strokeWidth={1} shapeRendering="crispEdges" />
            {yTickVals.map((v) => (
              <text key={`y${v}`} x={-8} y={s.y(v)} dy="0.32em" textAnchor="end" fontSize={11} fill="var(--chart-text)" className="tabular">
                {yFormat(v)}
              </text>
            ))}
            {xTickVals.map((v) => (
              <text key={`x${v}`} x={s.x(v)} y={h + 17} textAnchor="middle" fontSize={11} fill="var(--chart-text)" className="tabular">
                {xFormat(v)}
              </text>
            ))}
            {xLabel && (
              <text x={w / 2} y={h + 35} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="var(--chart-text)">
                {xLabel}
              </text>
            )}
            {yLabel && (
              <text transform={`translate(${-m.left + 11},${h / 2}) rotate(-90)`} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="var(--chart-text)">
                {yLabel}
              </text>
            )}
            <g clipPath={`url(#${clipId})`}>{children?.(s)}</g>
            {hover && <line x1={s.x(hover.info.x)} x2={s.x(hover.info.x)} y1={0} y2={h} stroke="var(--am-muted)" strokeWidth={1} opacity={0.6} pointerEvents="none" />}
            {(crosshair || onClickData) && (
              <rect
                width={w}
                height={h}
                fill="transparent"
                // Touch: horizontal drags scrub the crosshair, vertical swipes still scroll the page.
                style={{ cursor: onClickData ? 'crosshair' : undefined, touchAction: crosshair ? 'pan-y' : undefined }}
                onPointerDown={(e) => {
                  if (!crosshair || e.pointerType === 'mouse') return;
                  clearTimeout(hideTimer.current);
                  const rect = (e.currentTarget as SVGRectElement).getBoundingClientRect();
                  const info = crosshair(s.invX(e.clientX - rect.left));
                  setHover(info ? { left: m.left + s.x(info.x), top: e.clientY - rect.top + m.top, info } : null);
                }}
                onPointerMove={(e) => {
                  if (!crosshair) return;
                  const rect = (e.currentTarget as SVGRectElement).getBoundingClientRect();
                  const px = e.clientX - rect.left;
                  const info = crosshair(s.invX(px));
                  if (!info) return setHover(null);
                  setHover({ left: m.left + s.x(info.x), top: e.clientY - rect.top + m.top, info });
                }}
                onPointerLeave={(e) => {
                  // A lifted finger "leaves" immediately: keep the readout visible for a moment.
                  if (e.pointerType === 'mouse') setHover(null);
                  else {
                    clearTimeout(hideTimer.current);
                    hideTimer.current = setTimeout(() => setHover(null), 2500);
                  }
                }}
                onClick={(e) => {
                  if (!onClickData) return;
                  const rect = (e.currentTarget as SVGRectElement).getBoundingClientRect();
                  onClickData(s.invX(e.clientX - rect.left), s.invY(e.clientY - rect.top));
                }}
              />
            )}
          </g>
        </svg>
      )}
      {hover && (
        <div
          className="pointer-events-none absolute z-10 min-w-36 rounded-xl border border-line bg-elevated px-3 py-2 text-xs shadow-xl"
          style={{
            left: hover.left > width * 0.62 ? undefined : hover.left + 12,
            right: hover.left > width * 0.62 ? width - hover.left + 12 : undefined,
            top: Math.max(0, hover.top - 24) + (showLegend ? 24 : 0),
          }}
        >
          {hover.info.title && <div className="mb-1 font-semibold text-muted">{hover.info.title}</div>}
          {hover.info.rows.map((r) => (
            <div key={r.label} className="flex items-center gap-2 py-0.5">
              {r.color && (
                <svg width="12" height="4" aria-hidden="true">
                  <line x1="1" x2="11" y1="2" y2="2" stroke={r.color} strokeWidth="2.4" strokeLinecap="round" />
                </svg>
              )}
              <span className="tabular font-semibold text-ink">{r.value}</span>
              <span className="text-muted">{r.label}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* --------------------------------- Layers --------------------------------- */

export function pathFromXY(s: Scales, xs: ArrayLike<number>, ys: ArrayLike<number>): string {
  let d = '';
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (!Number.isFinite(y)) {
      pen = false;
      continue;
    }
    d += `${pen ? 'L' : 'M'}${s.x(xs[i]).toFixed(1)},${s.y(y).toFixed(1)}`;
    pen = true;
  }
  return d;
}

export function pathFromPoints(s: Scales, pts: ReadonlyArray<readonly [number, number]>): string {
  let d = '';
  for (let i = 0; i < pts.length; i++) d += `${i ? 'L' : 'M'}${s.x(pts[i][0]).toFixed(1)},${s.y(pts[i][1]).toFixed(1)}`;
  return d;
}

export function Line({
  s,
  points,
  xs,
  ys,
  color,
  width = 2,
  dashed,
  opacity = 1,
}: {
  s: Scales;
  points?: ReadonlyArray<readonly [number, number]>;
  xs?: ArrayLike<number>;
  ys?: ArrayLike<number>;
  color: string;
  width?: number;
  dashed?: boolean;
  opacity?: number;
}) {
  const d = points ? pathFromPoints(s, points) : xs && ys ? pathFromXY(s, xs, ys) : '';
  return <path d={d} fill="none" stroke={color} strokeWidth={width} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={dashed ? '6 5' : undefined} opacity={opacity} />;
}

export function Area({ s, points, color, opacity = 0.1, base }: { s: Scales; points: ReadonlyArray<readonly [number, number]>; color: string; opacity?: number; base?: number }) {
  if (!points.length) return null;
  const b = s.y(base ?? Math.max(s.yDomain[0], Math.min(0, s.yDomain[1])));
  const d = `${pathFromPoints(s, points)}L${s.x(points[points.length - 1][0]).toFixed(1)},${b.toFixed(1)}L${s.x(points[0][0]).toFixed(1)},${b.toFixed(1)}Z`;
  return <path d={d} fill={color} opacity={opacity} />;
}

export function Band({ s, xs, lower, upper, color, opacity = 0.12 }: { s: Scales; xs: ArrayLike<number>; lower: ArrayLike<number>; upper: ArrayLike<number>; color: string; opacity?: number }) {
  let d = '';
  for (let i = 0; i < xs.length; i++) d += `${i ? 'L' : 'M'}${s.x(xs[i]).toFixed(1)},${s.y(upper[i]).toFixed(1)}`;
  for (let i = xs.length - 1; i >= 0; i--) d += `L${s.x(xs[i]).toFixed(1)},${s.y(lower[i]).toFixed(1)}`;
  return <path d={`${d}Z`} fill={color} opacity={opacity} />;
}

export interface BarDatum {
  x0: number;
  x1: number;
  y: number;
}

export function Bars({ s, bars, color, opacity = 1, gap = 2, radius = 4, base = 0 }: { s: Scales; bars: BarDatum[]; color: string | ((b: BarDatum, i: number) => string); opacity?: number; gap?: number; radius?: number; base?: number }) {
  const by = s.y(base);
  return (
    <g opacity={opacity}>
      {bars.map((b, i) => {
        const left = s.x(b.x0) + gap / 2;
        const right = s.x(b.x1) - gap / 2;
        const bw = right - left;
        if (bw <= 0.2 || b.y === base) return null;
        const top = s.y(b.y);
        const up = b.y > base;
        const hgt = Math.abs(by - top);
        const r = Math.min(radius, bw / 2, hgt);
        const fill = typeof color === 'function' ? color(b, i) : color;
        const d = up
          ? `M${left},${by}L${left},${top + r}Q${left},${top} ${left + r},${top}L${right - r},${top}Q${right},${top} ${right},${top + r}L${right},${by}Z`
          : `M${left},${by}L${left},${top - r}Q${left},${top} ${left + r},${top}L${right - r},${top}Q${right},${top} ${right},${top - r}L${right},${by}Z`;
        return <path key={i} d={d} fill={fill} />;
      })}
    </g>
  );
}

export function Dots({ s, points, color, r = 4, ring = true, opacity = 1 }: { s: Scales; points: ReadonlyArray<readonly [number, number]>; color: string; r?: number; ring?: boolean; opacity?: number }) {
  return (
    <g opacity={opacity}>
      {points.map((p, i) => (
        <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={r} fill={color} stroke={ring ? 'var(--am-surface)' : 'none'} strokeWidth={ring ? 2 : 0} />
      ))}
    </g>
  );
}

export function HLine({ s, y, color = 'var(--am-faint)', dashed = true, label, width = 1.5 }: { s: Scales; y: number; color?: string; dashed?: boolean; label?: string; width?: number }) {
  const py = s.y(y);
  return (
    <g>
      <line x1={0} x2={s.w} y1={py} y2={py} stroke={color} strokeWidth={width} strokeDasharray={dashed ? '5 4' : undefined} />
      {label && (
        <text x={s.w - 4} y={py - 5} textAnchor="end" fontSize={11} fontWeight={600} fill="var(--chart-text)">
          {label}
        </text>
      )}
    </g>
  );
}

export function VLine({ s, x, color = 'var(--am-faint)', dashed = true, label, labelY = 12, width = 1.5 }: { s: Scales; x: number; color?: string; dashed?: boolean; label?: string; labelY?: number; width?: number }) {
  const px = s.x(x);
  const nearRight = px > s.w * 0.8;
  return (
    <g>
      <line x1={px} x2={px} y1={0} y2={s.h} stroke={color} strokeWidth={width} strokeDasharray={dashed ? '5 4' : undefined} />
      {label && (
        <text x={nearRight ? px - 5 : px + 5} y={labelY} textAnchor={nearRight ? 'end' : 'start'} fontSize={11} fontWeight={600} fill="var(--chart-text)">
          {label}
        </text>
      )}
    </g>
  );
}

export function Label({ s, x, y, children, anchor = 'start', dx = 0, dy = 0, weight = 600 }: { s: Scales; x: number; y: number; children: ReactNode; anchor?: 'start' | 'middle' | 'end'; dx?: number; dy?: number; weight?: number }) {
  let px = s.x(x) + dx;
  let side = anchor;
  // Plot children are clipped 6px outside the plot, so a label that would run past an edge (a point near the right
  // edge of a narrow phone chart) moves to the other side of its point.
  if (typeof children === 'string' || typeof children === 'number') {
    const width = String(children).length * 6.6;
    if (side === 'start' && px + width > s.w + 6 && s.x(x) - dx - width >= -6) {
      side = 'end';
      px = s.x(x) - dx;
    } else if (side === 'end' && px - width < -6 && s.x(x) - dx + width <= s.w + 6) {
      side = 'start';
      px = s.x(x) - dx;
    }
  }
  return (
    <text x={px} y={s.y(y) + dy} textAnchor={side} fontSize={11} fontWeight={weight} fill="var(--chart-text)">
      {children}
    </text>
  );
}

/** Nearest index in a sorted array. */
export function nearestIndex(xs: ArrayLike<number>, x: number): number {
  let lo = 0;
  let hi = xs.length - 1;
  if (hi < 0) return -1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid;
    else hi = mid;
  }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}

/** Compact count for chart caps: 950, 1.3k, 12k. */
const compact = (v: number) => (Math.abs(v) < 1000 ? String(v) : `${(v / 1000).toFixed(Math.abs(v) < 10000 ? 1 : 0).replace(/\.0$/, '')}k`);

/**
 * Simple column chart built from HTML for dashboards (≤ 24px bars, value on the cap). Give a `short` label
 * (e.g. "Mo") for columns whose label is too wide when the chart is narrow.
 */
export function MiniColumns({ data, height = 120, highlightLast = true, format = compact }: { data: { label: string; short?: string; value: number }[]; height?: number; highlightLast?: boolean; format?: (v: number) => string }) {
  const max = Math.max(1, ...data.map((d) => d.value));
  return (
    <div className="@container flex items-end justify-between gap-1.5" style={{ height }}>
      {data.map((d, i) => {
        const hgt = (d.value / max) * (height - 38);
        const last = highlightLast && i === data.length - 1;
        return (
          <div key={d.label + i} className="group flex min-w-0 flex-1 flex-col items-center gap-1" title={`${d.label}: ${d.value}`}>
            <span className={cn('tabular text-[11px] font-semibold whitespace-nowrap', d.value ? 'text-muted' : 'text-transparent')}>{format(d.value)}</span>
            <div
              className={cn('w-full max-w-6 rounded-t-[4px] transition-all duration-500', last ? 'bg-brand-gradient' : 'bg-brand/45 group-hover:bg-brand/70')}
              style={{ height: Math.max(d.value ? 4 : 2, hgt), opacity: d.value ? 1 : 0.35 }}
            />
            <span className={cn('text-[11px] whitespace-nowrap', last ? 'font-bold text-ink' : 'text-faint')}>
              {d.short ? (
                <>
                  <span className="@[15rem]:hidden">{d.short}</span>
                  <span className="hidden @[15rem]:inline">{d.label}</span>
                </>
              ) : (
                d.label
              )}
            </span>
          </div>
        );
      })}
    </div>
  );
}
