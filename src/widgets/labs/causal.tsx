import { useMemo, useState } from 'react';
import { Bars, C, Plot, VLine, useSafeId, type BarDatum } from '@/components/charts';
import { Slider, Stat, Toggle } from '@/components/ui';
import { fmt } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { ADJUSTABLE, DAG_EDGES, TRUE_DIRECT, TRUE_TOTAL, analysePaths, olsEffect, replicateEstimates, simulateScm, type DagVar } from '@/lib/ml/causal';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, type WidgetProps } from '../common';

/* -------------------------------- Causal DAG -------------------------------- */

const REPS = 200;
const LO = -0.75;
const HI = 2;
const BIN = 0.05;

const POS: Record<string, [number, number]> = {
  Z: [60, 40],
  C: [200, 40],
  P: [340, 40],
  U: [200, 94],
  T: [60, 142],
  Y: [340, 142],
  M: [200, 190],
  K: [200, 240],
};
const R = 17;

type Tone = 'causal' | 'blocked' | 'open' | 'plain';
const TONE_COLOR: Record<Tone, string> = { causal: C.green, blocked: 'var(--am-faint)', open: C.red, plain: 'var(--am-faint)' };

function edgeTone(from: string, to: string, adjusted: readonly DagVar[]): Tone {
  const has = (v: DagVar) => adjusted.includes(v);
  if (from === 'T' && to === 'Y') return 'causal';
  if ((from === 'T' && to === 'M') || (from === 'M' && to === 'Y')) return has('M') ? 'blocked' : 'causal';
  if (from === 'C') return has('C') ? 'plain' : 'open';
  if (from === 'U') return 'open';
  if (to === 'K') return has('K') ? 'open' : 'plain';
  return 'plain';
}

function DagView({ adjusted, hidden, onToggle }: { adjusted: readonly DagVar[]; hidden: boolean; onToggle: (v: DagVar) => void }) {
  const id = useSafeId('dag');
  const edges: (readonly [string, string])[] = [...DAG_EDGES, ...(hidden ? ([['U', 'T'], ['U', 'Y']] as const) : [])];
  const nodes = ['Z', 'C', 'P', 'T', 'Y', 'M', 'K', ...(hidden ? ['U'] : [])];
  return (
    <svg viewBox="0 0 400 270" className="block h-auto w-full" role="img" aria-label="The causal graph. Adjusted variables are drawn as squares.">
      <defs>
        {(Object.keys(TONE_COLOR) as Tone[]).map((tone) => (
          <marker key={tone} id={`${id}-${tone}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill={TONE_COLOR[tone]} />
          </marker>
        ))}
      </defs>
      {edges.map(([from, to]) => {
        const [ax, ay] = POS[from];
        const [bx, by] = POS[to];
        const len = Math.hypot(bx - ax, by - ay);
        const ux = (bx - ax) / len;
        const uy = (by - ay) / len;
        const tone = edgeTone(from, to, adjusted);
        return (
          <line
            key={`${from}${to}`}
            x1={ax + ux * R}
            y1={ay + uy * R}
            x2={bx - ux * (R + 2)}
            y2={by - uy * (R + 2)}
            stroke={TONE_COLOR[tone]}
            strokeWidth={tone === 'plain' || tone === 'blocked' ? 1.6 : 2.4}
            strokeDasharray={tone === 'blocked' || from === 'U' ? '5 4' : undefined}
            markerEnd={`url(#${id}-${tone})`}
          />
        );
      })}
      {nodes.map((v) => {
        const [x, y] = POS[v];
        const adjustable = (ADJUSTABLE as readonly string[]).includes(v);
        const isAdjusted = adjusted.includes(v as DagVar);
        const fill = v === 'T' ? C.blue : v === 'Y' ? C.orange : isAdjusted ? 'var(--am-ink)' : 'var(--am-surface-2)';
        const text = v === 'T' || v === 'Y' || isAdjusted ? 'var(--am-surface)' : 'var(--am-ink)';
        return (
          <g
            key={v}
            onClick={adjustable ? () => onToggle(v as DagVar) : undefined}
            style={{ cursor: adjustable ? 'pointer' : undefined }}
            role={adjustable ? 'button' : undefined}
            aria-label={adjustable ? `${isAdjusted ? 'Stop adjusting' : 'Adjust'} for ${v}` : undefined}
          >
            {isAdjusted ? (
              <rect x={x - R} y={y - R} width={2 * R} height={2 * R} rx={5} fill={fill} stroke="var(--am-ink)" strokeWidth={2} />
            ) : (
              <circle cx={x} cy={y} r={R} fill={fill} stroke={v === 'U' ? 'var(--am-muted)' : 'var(--am-line-strong)'} strokeWidth={1.6} strokeDasharray={v === 'U' ? '4 3' : undefined} />
            )}
            <text x={x} y={y} dy="0.35em" textAnchor="middle" fontSize={15} fontWeight={700} fill={text} pointerEvents="none">
              {v}
            </text>
          </g>
        );
      })}
      <text x={POS.T[0]} y={POS.T[1] + R + 15} textAnchor="middle" fontSize={11} fill="var(--chart-text)">
        treatment
      </text>
      <text x={POS.Y[0]} y={POS.Y[1] + R + 15} textAnchor="middle" fontSize={11} fill="var(--chart-text)">
        outcome
      </text>
    </svg>
  );
}

export function CausalDagLab(props: WidgetProps) {
  const [adjusted, setAdjusted] = useState<DagVar[]>([]);
  const [hidden, setHidden] = useState(false);
  const [rows, setRows] = useState(300);
  const [seed, reroll] = useSeed(1);

  const toggle = (v: DagVar) => setAdjusted((cur) => ADJUSTABLE.filter((x) => (x === v ? !cur.includes(x) : cur.includes(x))));
  const estimates = useMemo(() => replicateEstimates(rows, hidden, adjusted, seed, REPS), [rows, hidden, adjusted, seed]);
  const one = useMemo(() => olsEffect(simulateScm(rows, hidden, new Random(seed)), adjusted), [rows, hidden, adjusted, seed]);
  const report = analysePaths(adjusted, hidden);

  const mean = estimates.reduce((s, e) => s + e, 0) / estimates.length;
  const spread = Math.sqrt(estimates.reduce((s, e) => s + (e - mean) ** 2, 0) / (estimates.length - 1));
  const bins = Math.round((HI - LO) / BIN);
  const counts = new Array<number>(bins).fill(0);
  for (const e of estimates) counts[Math.min(bins - 1, Math.max(0, Math.floor((e - LO) / BIN)))]++;
  const bars: BarDatum[] = counts.map((y, i) => ({ x0: LO + i * BIN, x1: LO + (i + 1) * BIN, y }));
  const unbiased = Math.abs(mean - TRUE_TOTAL) < 0.05;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="This sample" value={fmt(one.coef, 2)} sub={`95% CI ± ${fmt(1.96 * one.se, 2)}`} />
          <Stat label={`Average of ${REPS}`} value={fmt(mean, 2)} sub={`truth: ${fmt(TRUE_TOTAL, 2)}`} tone={unbiased ? 'good' : 'bad'} />
          <Stat label="Spread" value={fmt(spread, 3)} sub="SD across samples" />
          <Stat label="Verdict" value={report.valid ? 'Unbiased' : 'Biased'} sub={report.reason} tone={report.valid ? 'good' : 'bad'} />
        </>
      }
      controls={
        <>
          {ADJUSTABLE.map((v) => (
            <Toggle key={v} checked={adjusted.includes(v)} onChange={() => toggle(v)} label={`Adjust for ${v}`} />
          ))}
          <Toggle checked={hidden} onChange={setHidden} label="Hidden confounder U" description="An unmeasured cause of both T and Y. It can't be adjusted for." />
          <Slider label="Rows per sample" value={rows} min={100} max={1000} step={50} onChange={setRows} hint="More rows make every estimate less noisy, but no amount of data removes bias." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New samples" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="The causal graph">
          <DagView adjusted={adjusted} hidden={hidden} onToggle={toggle} />
          <div className="mt-2 space-y-1 text-xs text-muted">
            <div>Tap a variable to adjust for it (squares are adjusted). Green arrows carry the effect, and red ones form open non-causal paths.</div>
            <div className="font-semibold text-ink-soft">
              {report.open.length ? `Open non-causal paths: ${report.open.join(', ')}` : 'Every non-causal path is blocked.'}
              {report.blocksMediator ? ' Adjusting for M blocks the path T → M → Y.' : ''}
            </div>
          </div>
        </ChartCard>
        <ChartCard title={`The effect of T, estimated in ${REPS} samples`}>
          <Plot
            height={250}
            xDomain={[LO, HI]}
            yDomain={[0, Math.max(...counts) * 1.25]}
            xLabel="regression coefficient of T"
            legend={[
              { label: 'estimates', color: C.violet, kind: 'box' },
              { label: 'true effect', color: C.green },
              { label: 'average estimate', color: C.blue, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={bars} color={C.violet} opacity={0.75} gap={1} radius={2} />
                {report.blocksMediator && <VLine s={s} x={TRUE_DIRECT} color={C.muted} label="direct effect" labelY={46} />}
                <VLine s={s} x={TRUE_TOTAL} color={C.green} dashed={false} width={2} label="truth" />
                <VLine s={s} x={mean} color={C.blue} label="average" labelY={28} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Each sample is drawn from the graph on the left with linear effects. Raising T by 1 raises Y by 0.6 directly and by another 0.4 through M, a total effect of 1. Each estimate is the coefficient of T in a regression of Y on T and the variables you adjust for. A valid adjustment set blocks every non-causal path from T to Y (here, the one through C) without blocking a causal path (adjusting for M does) or opening a new one (adjusting for the collider K does). Z and P lie on no path between T and Y, so adjusting for them leaves the estimate unbiased but changes its precision. When the hidden confounder U is on, no adjustment set works.
      </Note>
    </LabFrame>
  );
}
