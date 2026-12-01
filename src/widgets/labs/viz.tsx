/** Shared SVG layers for the ML labs: decision-boundary heatmaps, class-coloured points, arrows. */
import type { ReactNode } from 'react';
import { C, type Scales } from '@/components/charts';
import type { Labeled } from '@/lib/ml/data';

/** Colours for class 0 and class 1, used consistently across every classification lab. */
export const CLASS_COLORS = [C.blue, C.orange] as const;

/**
 * Shades the plot area by a model's probability of class 1: blue where it predicts class 0,
 * orange where it predicts class 1, more saturated the more confident it is.
 */
export function ProbabilityMap({ s, prob, res = 48, strength = 0.42 }: { s: Scales; prob: (x: number, y: number) => number; res?: number; strength?: number }) {
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const dx = (x1 - x0) / res;
  const dy = (y1 - y0) / res;
  const cells: ReactNode[] = [];
  for (let i = 0; i < res; i++) {
    for (let j = 0; j < res; j++) {
      const cx = x0 + (i + 0.5) * dx;
      const cy = y0 + (j + 0.5) * dy;
      const p = prob(cx, cy);
      if (!Number.isFinite(p)) continue;
      const conf = Math.abs(p - 0.5) * 2;
      cells.push(
        <rect
          key={i * res + j}
          x={s.x(x0 + i * dx)}
          y={s.y(y0 + (j + 1) * dy)}
          width={s.x(x0 + dx) - s.x(x0) + 0.6}
          height={s.y(y0) - s.y(y0 + dy) + 0.6}
          fill={p >= 0.5 ? CLASS_COLORS[1] : CLASS_COLORS[0]}
          fillOpacity={0.06 + strength * conf}
        />,
      );
    }
  }
  return <g shapeRendering="crispEdges">{cells}</g>;
}

/** A heatmap of any scalar field normalised to [0, 1], drawn in one hue (for loss surfaces). */
export function FieldMap({ s, value, res = 44, color = C.violet, max = 0.55 }: { s: Scales; value: (x: number, y: number) => number; res?: number; color?: string; max?: number }) {
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const dx = (x1 - x0) / res;
  const dy = (y1 - y0) / res;
  const cells: ReactNode[] = [];
  for (let i = 0; i < res; i++) {
    for (let j = 0; j < res; j++) {
      const v = value(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy);
      if (!Number.isFinite(v)) continue;
      cells.push(<rect key={i * res + j} x={s.x(x0 + i * dx)} y={s.y(y0 + (j + 1) * dy)} width={s.x(x0 + dx) - s.x(x0) + 0.6} height={s.y(y0) - s.y(y0 + dy) + 0.6} fill={color} fillOpacity={max * (1 - Math.min(1, Math.max(0, v)))} />);
    }
  }
  return <g shapeRendering="crispEdges">{cells}</g>;
}

/** Training points coloured by class; test points drawn hollow. */
export function ClassPoints({ s, data, r = 3.6, hollow = false, highlight }: { s: Scales; data: readonly Labeled[]; r?: number; hollow?: boolean; highlight?: (d: Labeled, i: number) => boolean }) {
  return (
    <g>
      {data.map((d, i) => {
        const color = CLASS_COLORS[d.label ? 1 : 0];
        const hl = highlight?.(d, i);
        return (
          <circle
            key={i}
            cx={s.x(d.x)}
            cy={s.y(d.y)}
            r={hl ? r + 2 : r}
            fill={hollow ? 'var(--am-surface)' : color}
            stroke={hollow ? color : hl ? 'var(--am-ink)' : 'var(--am-surface)'}
            strokeWidth={hollow ? 1.8 : hl ? 2 : 1}
          />
        );
      })}
    </g>
  );
}

/** A straight arrow in data coordinates. */
export function Arrow({ s, from, to, color = 'var(--am-ink)', width = 2, label }: { s: Scales; from: readonly [number, number]; to: readonly [number, number]; color?: string; width?: number; label?: string }) {
  const x1 = s.x(from[0]);
  const y1 = s.y(from[1]);
  const x2 = s.x(to[0]);
  const y2 = s.y(to[1]);
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (len < 1) return null;
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const head = Math.min(9, len * 0.4);
  const hx = x2 - ux * head;
  const hy = y2 - uy * head;
  return (
    <g>
      <line x1={x1} y1={y1} x2={hx} y2={hy} stroke={color} strokeWidth={width} strokeLinecap="round" />
      <polygon points={`${x2},${y2} ${hx - uy * head * 0.5},${hy + ux * head * 0.5} ${hx + uy * head * 0.5},${hy - ux * head * 0.5}`} fill={color} />
      {label && (
        <text x={x2 + ux * 8} y={y2 + uy * 8} dy="0.32em" textAnchor={ux >= 0 ? 'start' : 'end'} fontSize={12} fontWeight={700} fill={color}>
          {label}
        </text>
      )}
    </g>
  );
}

/** A grid of square cells shaded by value in [0, 1] (images, attention maps, feature maps). */
export function CellGrid({
  values,
  size = 14,
  gap = 1,
  color = 'var(--am-ink)',
  label,
  highlight,
  onCellClick,
}: {
  values: readonly (readonly number[])[];
  size?: number;
  gap?: number;
  color?: string;
  label?: (r: number, c: number, v: number) => string | null;
  highlight?: (r: number, c: number) => boolean;
  onCellClick?: (r: number, c: number) => void;
}) {
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  const w = cols * (size + gap);
  const h = rows * (size + gap);
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="block max-w-full" role="img">
      {values.map((row, r) =>
        row.map((v, c) => {
          const txt = label?.(r, c, v);
          return (
            <g key={`${r}-${c}`} onClick={onCellClick ? () => onCellClick(r, c) : undefined} style={onCellClick ? { cursor: 'pointer' } : undefined}>
              <rect x={c * (size + gap)} y={r * (size + gap)} width={size} height={size} rx={size > 18 ? 4 : 2} fill="var(--am-surface-2)" />
              <rect x={c * (size + gap)} y={r * (size + gap)} width={size} height={size} rx={size > 18 ? 4 : 2} fill={color} fillOpacity={Math.max(0, Math.min(1, v))} stroke={highlight?.(r, c) ? 'var(--am-brand)' : 'none'} strokeWidth={2} />
              {txt && (
                <text x={c * (size + gap) + size / 2} y={r * (size + gap) + size / 2} dy="0.35em" textAnchor="middle" fontSize={Math.max(8, size * 0.32)} fontWeight={600} fill={v > 0.55 ? 'var(--am-surface)' : 'var(--am-ink)'} className="tabular">
                  {txt}
                </text>
              )}
            </g>
          );
        }),
      )}
    </svg>
  );
}
