import { useMemo, useState } from 'react';
import { C, Dots, HLine, Legend, Line, Plot, VLine, extent } from '@/components/charts';
import { Slider, Stat } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import {
  accuracyOn,
  classSeparation,
  edgeHomophily,
  layoutGraph,
  makeCommunityGraph,
  makeNodeFeatures,
  nearestCentroid,
  pickLabelled,
  propagate,
  type CommunityGraph,
} from '@/lib/ml/graphs';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';

/* ------------------------------ Message passing ------------------------------ */

const NODES = 60;
const CLASSES = 3;
const DEGREE = 5;
const MAX_LAYERS = 20;
const CLASS_COLOR = [C.blue, C.orange, C.green];
const DEPTHS = Array.from({ length: MAX_LAYERS + 1 }, (_, k) => k);

/** Propagates the features through every depth and classifies the nodes at each one. */
function runDepths(g: CommunityGraph, X: number[][], labelled: boolean[], alpha: number) {
  const unlabelled = labelled.map((b) => !b);
  const feats = propagate(g, X, MAX_LAYERS, alpha);
  const fits = feats.map((H) => nearestCentroid(H, g.labels, labelled, g.classes));
  return { feats, fits, acc: fits.map((f) => accuracyOn(f.pred, g.labels, unlabelled)) };
}

const VIEW_W = 400;
const VIEW_H = 270;
const PAD = 12;

function NetworkView({ g, pos, pred, labelled }: { g: CommunityGraph; pos: [number, number][]; pred: number[]; labelled: boolean[] }) {
  const px = (p: [number, number]) => PAD + p[0] * (VIEW_W - 2 * PAD);
  const py = (p: [number, number]) => PAD + p[1] * (VIEW_H - 2 * PAD);
  return (
    <svg viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} className="block h-auto w-full" role="img" aria-label="The graph, with each node coloured by its predicted class">
      {g.edges.map(([i, j]) => (
        <line key={`${i}-${j}`} x1={px(pos[i])} y1={py(pos[i])} x2={px(pos[j])} y2={py(pos[j])} stroke="var(--am-faint)" strokeOpacity={0.55} strokeWidth={1} />
      ))}
      {pos.map((p, i) =>
        labelled[i] ? (
          <rect
            key={i}
            x={px(p) - 6.5}
            y={py(p) - 6.5}
            width={13}
            height={13}
            rx={2.5}
            fill={CLASS_COLOR[g.labels[i]]}
            stroke="var(--am-ink)"
            strokeWidth={2}
          />
        ) : (
          <circle key={i} cx={px(p)} cy={py(p)} r={5.5} fill={CLASS_COLOR[pred[i]]} stroke={CLASS_COLOR[g.labels[i]]} strokeWidth={2.4} />
        ),
      )}
    </svg>
  );
}

export function MessagePassingLab(props: WidgetProps) {
  const [layers, setLayers] = useState(num(props, 'layers', 0));
  const [homophily, setHomophily] = useState(num(props, 'homophily', 0.85));
  const [noise, setNoise] = useState(num(props, 'noise', 1.4));
  const [perClass, setPerClass] = useState(num(props, 'labelled', 3));
  const [alpha, setAlpha] = useState(num(props, 'alpha', 0));
  const [seed, reroll] = useSeed(5);

  const graph = useMemo(() => makeCommunityGraph(NODES, CLASSES, DEGREE, homophily, new Random(seed)), [seed, homophily]);
  const pos = useMemo(() => layoutGraph(graph, new Random(seed + 3)), [graph, seed]);
  const X = useMemo(() => makeNodeFeatures(graph, noise, new Random(seed + 1)), [graph, noise, seed]);
  const labelled = useMemo(() => pickLabelled(graph, perClass, new Random(seed + 2)), [graph, perClass, seed]);
  const run = useMemo(() => runDepths(graph, X, labelled, alpha), [graph, X, labelled, alpha]);
  const plain = useMemo(() => (alpha > 0 ? runDepths(graph, X, labelled, 0) : null), [graph, X, labelled, alpha]);

  const acc = run.acc[layers];
  const best = Math.max(...run.acc);
  const bestDepth = run.acc.indexOf(best);
  const H = run.feats[layers];
  const fit = run.fits[layers];
  const separation = classSeparation(H, graph.labels, CLASSES);
  // Zoom to the current features (the same range on both axes), so what's left of the classes stays visible.
  const domain = extent(H.flat(), 0.08);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat
            label="Accuracy"
            value={pct(acc, 0)}
            sub={`at 0 layers: ${pct(run.acc[0], 0)}`}
            tone={acc > run.acc[0] + 0.1 ? 'good' : acc < run.acc[0] - 0.05 ? 'bad' : undefined}
          />
          <Stat label="Best depth" value={`${bestDepth} layer${bestDepth === 1 ? '' : 's'}`} sub={`${pct(best, 0)} accuracy`} />
          <Stat label="Class separation" value={fmt(separation, 2)} sub="between ÷ within" />
          <Stat label="Edge homophily" value={pct(edgeHomophily(graph), 0)} sub="same-class edges" />
        </>
      }
      controls={
        <>
          <Slider label="Layers k" value={layers} min={0} max={MAX_LAYERS} onChange={setLayers} hint="How many rounds of message passing: each round averages every node's features with its neighbours'." />
          <Slider
            label="Homophily"
            value={homophily}
            min={0.1}
            max={0.95}
            step={0.05}
            onChange={setHomophily}
            format={(v) => pct(v, 0)}
            hint="The share of edges that join two nodes of the same class. Below about a third, neighbours mostly belong to other classes."
          />
          <Slider label="Feature noise" value={noise} min={0.4} max={2.5} step={0.1} onChange={setNoise} format={(v) => fmt(v, 1)} hint="How noisy each node's own two features are." />
          <Slider label="Labelled per class" value={perClass} min={1} max={10} onChange={setPerClass} hint="Nodes whose class is known (squares). Every other node is classified." />
          <Slider
            label="Teleport α"
            value={alpha}
            min={0}
            max={0.5}
            step={0.05}
            onChange={setAlpha}
            format={(v) => fmt(v, 2)}
            hint="Each round keeps a share α of every node's starting features, as APPNP does. Above zero, the features can't collapse."
          />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New graph" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={`The graph after ${layers} layer${layers === 1 ? '' : 's'}`}>
          <Legend
            items={CLASS_COLOR.map((color, c) => ({ label: `class ${c + 1}`, color, kind: 'dot' as const }))}
          />
          <NetworkView g={graph} pos={pos} pred={fit.pred} labelled={labelled} />
          <div className="mt-2 text-xs text-muted">Fill is the predicted class and the ring is the true class. Squares are the labelled nodes.</div>
        </ChartCard>
        <ChartCard title="Node features">
          <Plot
            height={250}
            xDomain={domain}
            yDomain={domain}
            legend={[
              ...CLASS_COLOR.map((color, c) => ({ label: `class ${c + 1}`, color, kind: 'dot' as const })),
              { label: 'labelled mean', color: C.ink, kind: 'dot' as const },
            ]}
          >
            {(s) => (
              <>
                {CLASS_COLOR.map((color, c) => (
                  <Dots key={c} s={s} points={H.filter((_, i) => graph.labels[i] === c).map((r) => [r[0], r[1]] as const)} color={color} r={3.6} opacity={0.85} />
                ))}
                {fit.centroids.map((m, c) => (
                  <circle key={c} cx={s.x(m[0])} cy={s.y(m[1])} r={7.5} fill={CLASS_COLOR[c]} stroke="var(--am-ink)" strokeWidth={2.5} />
                ))}
              </>
            )}
          </Plot>
          <div className="mt-2 text-xs text-muted">The axes zoom to fit. Each node is classified by the nearest mean of the labelled nodes' features.</div>
        </ChartCard>
      </div>
      <ChartCard title="Accuracy at every depth">
        <Plot
          height={210}
          xDomain={[0, MAX_LAYERS]}
          yDomain={[0, 1]}
          xLabel="layers k"
          yFormat={(v) => pct(v, 0)}
          legend={[
            { label: alpha > 0 ? `teleport α = ${fmt(alpha, 2)}` : 'accuracy', color: C.blue },
            ...(plain ? [{ label: 'no teleport', color: C.muted }] : []),
            { label: 'chance', color: C.muted, dashed: true },
          ]}
        >
          {(s) => (
            <>
              <HLine s={s} y={1 / CLASSES} color={C.muted} />
              <VLine s={s} x={layers} />
              {plain && <Line s={s} xs={DEPTHS} ys={plain.acc} color={C.muted} />}
              <Line s={s} xs={DEPTHS} ys={run.acc} color={C.blue} />
              <Dots s={s} points={[[layers, acc]]} color={C.blue} r={5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        Each layer replaces every node's features with a weighted average of its own and its neighbours' features, using the GCN weights 1/√(d̃ᵢd̃ⱼ), where d̃ counts a node's neighbours plus itself. When most edges join nodes of the same class, a few rounds average the noise away and the classes separate. Many rounds keep averaging until every feature column is just a multiple of √d̃: the class information is gone, and that's over-smoothing. Real GNNs also learn weight matrices between the rounds, but the averaging, and its limit, is the same.
      </Note>
    </LabFrame>
  );
}
