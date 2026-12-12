import { useMemo, useRef, useState, type ReactNode } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { C, Legend, Line, Plot, SERIES } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt } from '@/lib/format';
import { useInterval, useMeasure, useSeed } from '@/lib/hooks';
import { angleBetween, contrastiveStep, embed, iou, makeEncoder, matchDetections, nms, type Box, type ContrastiveObjective, type DetectionOutcome, type Encoder } from '@/lib/ml/vision';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, str, type WidgetProps } from '../common';

/**
 * A responsive SVG drawn in "scene units" with a fixed aspect ratio, so boxes and circles keep their true
 * shape at any width. Children get a scale factor (pixels per unit); text is sized in pixels.
 */
function SceneSvg({ width: sceneW, height: sceneH, maxWidth, label, children }: { width: number; height: number; maxWidth?: number; label: string; children: (k: number) => ReactNode }) {
  const [ref, px] = useMeasure<HTMLDivElement>();
  const k = px / sceneW;
  return (
    <div ref={ref} className="mx-auto w-full" style={{ maxWidth }}>
      {px > 0 && (
        <svg width={px} height={sceneH * k} role="img" aria-label={label} className="block">
          {children(k)}
        </svg>
      )}
    </div>
  );
}

/* ------------------------------ Object detection ------------------------------ */

type Scene = 'spread' | 'crowd';

const SCENE_W = 160;
const SCENE_H = 100;
const box = (x1: number, y1: number, x2: number, y2: number): Box => ({ x1, y1, x2, y2 });
const SCENES: Record<Scene, Box[]> = {
  spread: [box(10, 14, 44, 84), box(56, 44, 100, 74), box(112, 10, 150, 50), box(114, 60, 148, 92)],
  // Two pairs of people standing close together: each pair overlaps with an IoU of about 0.3 to 0.4.
  crowd: [box(16, 12, 48, 86), box(30, 14, 62, 88), box(92, 18, 126, 82), box(108, 22, 142, 88)],
};
const SCENE_LABEL: Record<Scene, string> = { spread: 'Spread out', crowd: 'Crowded' };
const OUTCOME_COLOR: Record<DetectionOutcome, string> = { hit: C.green, duplicate: C.orange, 'false-alarm': C.red };
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Seven jittered candidate boxes per object, scored higher the better they fit, plus a few false alarms. */
function makeCandidates(truth: readonly Box[], r: Random): { boxes: Box[]; scores: number[] } {
  const boxes: Box[] = [];
  const scores: number[] = [];
  for (const g of truth) {
    const w = g.x2 - g.x1;
    const h = g.y2 - g.y1;
    for (let j = 0; j < 7; j++) {
      const sd = j === 0 ? 0.03 : 0.04 + 0.015 * j;
      const xs = [g.x1 + r.normal(0, sd * w), g.x2 + r.normal(0, sd * w)].sort((a, b) => a - b);
      const ys = [g.y1 + r.normal(0, sd * h), g.y2 + r.normal(0, sd * h)].sort((a, b) => a - b);
      const b = box(clamp(xs[0], 0, SCENE_W - 4), clamp(ys[0], 0, SCENE_H - 4), clamp(Math.max(xs[1], xs[0] + 4), 4, SCENE_W), clamp(Math.max(ys[1], ys[0] + 4), 4, SCENE_H));
      boxes.push(b);
      scores.push(clamp(0.15 + 0.8 * iou(b, g) ** 2 + r.normal(0, 0.04), 0.05, 0.99));
    }
  }
  for (let k = 0; k < 4; k++) {
    const w = r.uniform(12, 30);
    const h = r.uniform(12, 30);
    const x1 = r.uniform(0, SCENE_W - w);
    const y1 = r.uniform(0, SCENE_H - h);
    boxes.push(box(x1, y1, x1 + w, y1 + h));
    scores.push(r.uniform(0.1, 0.5));
  }
  return { boxes, scores };
}

/** Lesson props: `scene` (spread | crowd). */
export function DetectionLab(props: WidgetProps) {
  const [scene, setScene] = useState<Scene>(() => ((str(props, 'scene', 'crowd') as string) === 'spread' ? 'spread' : 'crowd'));
  const [iouThreshold, setIouThreshold] = useState(0.5);
  const [scoreThreshold, setScoreThreshold] = useState(0.4);
  const [showSuppressed, setShowSuppressed] = useState(true);
  const [seed, reroll] = useSeed(12);
  const truth = SCENES[scene];
  const { boxes, scores } = useMemo(() => makeCandidates(truth, new Random(seed)), [truth, seed]);

  const above = boxes.map((_, i) => i).filter((i) => scores[i] >= scoreThreshold);
  const kept = nms(
    above.map((i) => boxes[i]),
    above.map((i) => scores[i]),
    iouThreshold,
  ).map((j) => above[j]);
  const keptSet = new Set(kept);
  const suppressed = above.filter((i) => !keptSet.has(i));
  const { outcomes, missed } = matchDetections(
    kept.map((i) => boxes[i]),
    truth,
  );
  const count = (o: DetectionOutcome) => outcomes.filter((x) => x === o).length;
  const hits = count('hit');

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Objects found" value={`${hits}/${truth.length}`} sub={`${kept.length} boxes kept`} tone={hits === truth.length ? 'good' : undefined} />
          <Stat label="Missed" value={missed} sub="true objects" tone={missed ? 'bad' : 'good'} />
          <Stat label="Duplicates" value={count('duplicate')} sub="extra boxes" tone={count('duplicate') ? 'bad' : 'good'} />
          <Stat label="False alarms" value={count('false-alarm')} sub="wrong place" tone={count('false-alarm') ? 'bad' : 'good'} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Scene</div>
            <Segmented size="sm" value={scene} onChange={setScene} options={(Object.keys(SCENE_LABEL) as Scene[]).map((s) => ({ value: s, label: SCENE_LABEL[s] }))} />
          </div>
          <Slider label="NMS IoU threshold" value={iouThreshold} min={0.1} max={0.95} step={0.05} onChange={setIouThreshold} format={(v) => fmt(v, 2)} hint="A box is removed if it overlaps a higher-scoring kept box by more than this." />
          <Slider label="Score threshold" value={scoreThreshold} min={0} max={0.9} step={0.05} onChange={setScoreThreshold} format={(v) => fmt(v, 2)} hint="Boxes scoring below this are dropped before NMS." />
          <Toggle checked={showSuppressed} onChange={setShowSuppressed} label="Show suppressed boxes" />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New detections" />}
    >
      <ChartCard title={`${above.length} candidate boxes above the score threshold → ${kept.length} after NMS`}>
        <SceneSvg width={SCENE_W} height={SCENE_H} maxWidth={620} label="Detected boxes over the true objects">
          {(k) => (
            <>
              <rect x={0} y={0} width={SCENE_W * k} height={SCENE_H * k} rx={10} fill="var(--am-surface-2)" />
              {truth.map((g, i) => (
                <rect key={`t${i}`} x={g.x1 * k} y={g.y1 * k} width={(g.x2 - g.x1) * k} height={(g.y2 - g.y1) * k} fill="none" stroke="var(--am-ink)" strokeOpacity={0.55} strokeWidth={1.5} strokeDasharray="6 4" />
              ))}
              {showSuppressed &&
                suppressed.map((i) => {
                  const b = boxes[i];
                  return <rect key={`s${i}`} x={b.x1 * k} y={b.y1 * k} width={(b.x2 - b.x1) * k} height={(b.y2 - b.y1) * k} fill="none" stroke="var(--am-faint)" strokeWidth={1} strokeDasharray="2 3" />;
                })}
              {kept.map((i, n) => {
                const b = boxes[i];
                const color = OUTCOME_COLOR[outcomes[n]];
                return (
                  <g key={`k${i}`}>
                    <rect x={b.x1 * k} y={b.y1 * k} width={(b.x2 - b.x1) * k} height={(b.y2 - b.y1) * k} fill={color} fillOpacity={0.08} stroke={color} strokeWidth={2} />
                    <text x={b.x1 * k + 3} y={b.y1 * k + 12} fontSize={10.5} fontWeight={700} fill={color} stroke="var(--am-surface-2)" strokeWidth={3} paintOrder="stroke" className="tabular">
                      {fmt(scores[i], 2)}
                    </text>
                  </g>
                );
              })}
            </>
          )}
        </SceneSvg>
        <Legend
          className="mt-3 mb-0"
          items={[
            { label: 'hit', color: OUTCOME_COLOR.hit, kind: 'box' },
            { label: 'duplicate', color: OUTCOME_COLOR.duplicate, kind: 'box' },
            { label: 'false alarm', color: OUTCOME_COLOR['false-alarm'], kind: 'box' },
            { label: 'true object', color: 'var(--am-ink)', dashed: true },
            { label: 'suppressed', color: 'var(--am-faint)', dashed: true },
          ]}
        />
      </ChartCard>
      <Note>
        The detector proposed seven boxes around each object, scored higher the better they fit, plus a few boxes on background. NMS keeps the best box, removes rivals that overlap it by more than the threshold, and repeats. A kept box is a hit if it overlaps a true object not already claimed with IoU of at least 0.5, as AP@0.5 counts it; a duplicate if its object was already claimed; and a false alarm if it fits no object that well. In the crowded scene, neighbouring people overlap each other with IoU of 0.3 to 0.4: set the threshold below that and one person&apos;s box deletes the other&apos;s; set it high and duplicates slip through.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Contrastive learning ------------------------------ */

const DIM = 6;
const CIRCLE = 1.32;
const OBJECTIVE_LABEL: Record<ContrastiveObjective, string> = { infonce: 'InfoNCE', positives: 'Positives only' };

function meanPairAngle(zs: ReadonlyArray<readonly [number, number]>): number {
  let total = 0;
  let pairs = 0;
  for (let i = 0; i < zs.length; i++)
    for (let j = i + 1; j < zs.length; j++) {
      total += angleBetween(zs[i], zs[j]);
      pairs++;
    }
  return pairs ? total / pairs : 0;
}

/** Lesson props: `objective` (infonce | positives). */
export function ContrastiveLab(props: WidgetProps) {
  const [objective, setObjectiveState] = useState<ContrastiveObjective>(() => ((str(props, 'objective', 'infonce') as string) === 'positives' ? 'positives' : 'infonce'));
  const [tau, setTau] = useState(0.2);
  const [count, setCount] = useState(6);
  const [noise, setNoise] = useState(0.8);
  const [seed, reroll] = useSeed(4);
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);

  const inputs = useMemo(() => {
    const r = new Random(seed);
    return Array.from({ length: count }, () => Array.from({ length: DIM }, () => r.normal()));
  }, [seed, count]);
  // One fixed pair of augmentations per image for drawing, so the picture doesn't flicker as it trains.
  const shownViews = useMemo(() => {
    const r = new Random(seed + 7);
    return inputs.map((x) => [0, 1].map(() => x.map((v) => v + r.normal(0, noise))));
  }, [inputs, noise, seed]);

  const encRef = useRef<Encoder | null>(null);
  const rngRef = useRef(new Random(1));
  const stepRef = useRef(0);
  // Loss after each tick, smoothed: every step draws fresh augmentations, so the raw loss is noisy.
  const history = useRef<[number, number][]>([]);
  const smoothed = useRef<number | null>(null);
  const keyRef = useRef('');
  const key = `${seed}|${count}`;
  if (keyRef.current !== key || !encRef.current) {
    keyRef.current = key;
    encRef.current = makeEncoder(DIM, new Random(seed + 11));
    rngRef.current = new Random(seed + 23);
    stepRef.current = 0;
    history.current = [];
    smoothed.current = null;
  }
  const enc = encRef.current;

  const resetEncoder = () => {
    encRef.current = makeEncoder(DIM, new Random(Math.floor(Math.random() * 1e9)));
    stepRef.current = 0;
    history.current = [];
    smoothed.current = null;
    setTick((t) => t + 1);
  };
  const setObjective = (o: ContrastiveObjective) => {
    // The two losses live on different scales, so start a fresh curve but keep the encoder.
    history.current = [];
    smoothed.current = null;
    setObjectiveState(o);
  };

  useInterval(
    () => {
      let loss = 0;
      for (let i = 0; i < 5; i++) loss += contrastiveStep(enc, inputs, { objective, tau, noise, lr: 0.3, r: rngRef.current }) / 5;
      stepRef.current += 5;
      smoothed.current = smoothed.current === null ? loss : 0.85 * smoothed.current + 0.15 * loss;
      history.current.push([stepRef.current, smoothed.current]);
      if (history.current.length > 400) history.current = history.current.filter((_, i) => i % 2 === 0);
      setTick((t) => t + 1);
    },
    running ? 60 : null,
  );

  const clean = inputs.map((x) => embed(enc, x));
  const views = shownViews.map((pair) => pair.map((v) => embed(enc, v)));
  const viewAngle = views.reduce((s, [a, b]) => s + angleBetween(a, b), 0) / Math.max(1, views.length);
  const spread = meanPairAngle(clean);
  const lastLoss = history.current.at(-1)?.[1];
  const losses = history.current.map(([, l]) => l);
  const lo = Math.min(0, ...losses);
  const hi = Math.max(0.1, ...losses);
  const pad = (hi - lo) * 0.08;
  const circle = Array.from({ length: 97 }, (_, i) => [Math.cos((i / 96) * 2 * Math.PI), Math.sin((i / 96) * 2 * Math.PI)] as [number, number]);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Training steps" value={stepRef.current} />
          <Stat label="Loss" value={lastLoss === undefined ? '—' : fmt(lastLoss, 3)} sub={OBJECTIVE_LABEL[objective]} />
          <Stat label="Between views" value={`${fmt(viewAngle, 0)}°`} sub="same image" tone={viewAngle < 25 ? 'good' : undefined} />
          <Stat label="Between images" value={`${fmt(spread, 0)}°`} sub={spread < 10 ? 'collapsed!' : 'different images'} tone={spread < 10 ? 'bad' : spread > 60 ? 'good' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Objective</div>
            <Segmented size="sm" value={objective} onChange={setObjective} options={(Object.keys(OBJECTIVE_LABEL) as ContrastiveObjective[]).map((o) => ({ value: o, label: OBJECTIVE_LABEL[o] }))} />
          </div>
          {objective === 'infonce' && <Slider label="Temperature" value={tau} min={0.05} max={1} step={0.05} onChange={setTau} format={(v) => fmt(v, 2)} />}
          <Slider label="Images in the batch" value={count} min={3} max={10} onChange={setCount} />
          <Slider label="Augmentation strength" value={noise} min={0} max={2} step={0.1} onChange={setNoise} format={(v) => fmt(v, 1)} hint="How much noise each view adds to its image." />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => setRunning((r) => !r)}>
            {running ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {running ? 'Pause' : 'Train'}
          </Button>
          <Button variant="secondary" size="sm" onClick={resetEncoder}>
            <RotateCcw className="h-4 w-4" /> New encoder
          </Button>
          <RerollButton onClick={reroll} label="New images" />
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <ChartCard title="Embeddings on the unit circle">
          <SceneSvg width={2 * CIRCLE} height={2 * CIRCLE} maxWidth={330} label="Each image's embedding and its two augmented views on the unit circle">
            {(k) => {
              const px = (v: number) => (v + CIRCLE) * k;
              const py = (v: number) => (CIRCLE - v) * k;
              return (
                <>
                  <path d={circle.map(([x, y], i) => `${i ? 'L' : 'M'}${px(x).toFixed(1)},${py(y).toFixed(1)}`).join('')} fill="none" stroke="var(--chart-grid)" strokeWidth={1.5} />
                  <line x1={px(-CIRCLE)} x2={px(CIRCLE)} y1={py(0)} y2={py(0)} stroke="var(--chart-grid)" strokeWidth={1} />
                  <line x1={px(0)} x2={px(0)} y1={py(-CIRCLE)} y2={py(CIRCLE)} stroke="var(--chart-grid)" strokeWidth={1} />
                  {views.map(([a, b], i) => {
                    const color = SERIES[i % SERIES.length];
                    return (
                      <g key={i}>
                        <line x1={px(a[0])} y1={py(a[1])} x2={px(b[0])} y2={py(b[1])} stroke={color} strokeWidth={1.5} strokeOpacity={0.6} />
                        <circle cx={px(a[0])} cy={py(a[1])} r={3.5} fill="var(--am-surface)" stroke={color} strokeWidth={1.6} />
                        <circle cx={px(b[0])} cy={py(b[1])} r={3.5} fill="var(--am-surface)" stroke={color} strokeWidth={1.6} />
                      </g>
                    );
                  })}
                  {clean.map((z, i) => (
                    <circle key={`c${i}`} cx={px(z[0])} cy={py(z[1])} r={6.5} fill={SERIES[i % SERIES.length]} stroke="var(--am-surface)" strokeWidth={2} />
                  ))}
                </>
              );
            }}
          </SceneSvg>
          <div className="mt-2 text-center text-xs text-muted">Filled: each image. Hollow: its two augmented views.</div>
        </ChartCard>
        <ChartCard title="Training loss (smoothed)">
          <Plot height={props.compact ? 220 : 260} xDomain={[0, Math.max(50, stepRef.current)]} yDomain={[lo - pad, hi + pad]} xLabel="training step" yFormat={(v) => fmt(v, 1)}>
            {(s) => history.current.length > 1 && <Line s={s} points={history.current} color={C.violet} />}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Each image is a point in a 6-dimensional input space. Every step makes two noisy views of each image (the augmentations), embeds them with one shared linear encoder followed by normalisation onto the circle, and nudges the encoder downhill. InfoNCE pulls the two views of an image together and pushes all the other views away, so the images spread around the circle. With positives only, the easiest win is to send every input to the same point: the views agree perfectly and the embedding says nothing about the image. That&apos;s collapse. Very strong augmentation hides what makes the images different, so even InfoNCE struggles to separate them.
      </Note>
    </LabFrame>
  );
}
