import { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { C, HLine, Legend, Line, Plot, nearestIndex } from '@/components/charts';
import { Button, Segmented, Slider, Stat } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useInterval, useMeasure, useSeed } from '@/lib/hooks';
import {
  CONCEPT_COUNT,
  HELD_OUT,
  TRAINED,
  captionOf,
  captionScores,
  clipStep,
  colourOf,
  makeClip,
  makeWorld,
  shapeOf,
  sigmoid,
  similarities,
  softmax,
  takeAlbum,
  takePicture,
  zeroShot,
  type ClipLoss,
  type ClipModel,
  type Picture,
} from '@/lib/ml/clip';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { ChartCard, LabFrame, Note, RerollButton, type WidgetProps } from '../common';

/* --------------------------------- Pictures --------------------------------- */

const PAINT = ['#e5484d', '#3b82f6', '#30a46c', '#eab308'];
const within = (v: number, limit: number) => Math.max(-limit, Math.min(limit, v));
const STAR = Array.from({ length: 10 }, (_, i) => {
  const a = -Math.PI / 2 + (i * Math.PI) / 5;
  const r = i % 2 ? 0.44 : 1.12;
  return [Math.cos(a) * r, Math.sin(a) * r];
});

/** A picture as the learner sees it. The encoder gets a list of numbers instead (see the lab's note). */
function Drawing({ picture, size, className }: { picture: Pick<Picture, 'concept' | 'details'>; size: number; className?: string }) {
  const [big, tilt, shift, shade] = picture.details.map((d) => within(d, 2));
  const r = 11 + 1.5 * big;
  const x = 20 + 2 * shift;
  const y = 20 - 1.5 * shift;
  const fill = PAINT[colourOf(picture.concept)];
  const poly = (pts: number[][]) => pts.map(([px, py]) => `${(x + r * px).toFixed(1)},${(y + r * py).toFixed(1)}`).join(' ');
  const shape = shapeOf(picture.concept);
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" className={cn('block rounded-md', className)} aria-hidden="true">
      <rect width={40} height={40} fill={`color-mix(in oklab, var(--am-ink) ${Math.round(14 + 5 * shade)}%, var(--am-surface))`} />
      <g transform={`rotate(${(12 * tilt).toFixed(1)} ${x} ${y})`} fill={fill}>
        {shape === 0 && <circle cx={x} cy={y} r={r} />}
        {shape === 1 && <polygon points={poly([[-0.88, -0.88], [0.88, -0.88], [0.88, 0.88], [-0.88, 0.88]])} />}
        {shape === 2 && <polygon points={poly([[0, -1.08], [1.06, 0.78], [-1.06, 0.78]])} />}
        {shape === 3 && <polygon points={poly(STAR)} />}
      </g>
    </svg>
  );
}

/* ----------------------------- Similarity matrix ----------------------------- */

type View = 'similarity' | 'rows' | 'columns' | 'pairs';

const LABEL = 30;
const HEADER = 88;

function MatchMatrix({ values, view, images, captions }: { values: readonly (readonly number[])[]; view: View; images: readonly Picture[]; captions: readonly number[] }) {
  const [ref, width] = useMeasure<HTMLDivElement>();
  const [at, setAt] = useState<[number, number] | null>(null);
  const n = values.length;
  const cell = Math.min(46, Math.max(0, (width - LABEL - 2) / n));
  const show = (v: number) => (view === 'similarity' ? fmt(v, 2).replace('-', '−') : pct(v, 0));
  const reading = at && at[0] < n && at[1] < n ? at : null;
  return (
    <div>
      <div ref={ref} className="w-full">
        {width > 0 && (
          <svg
            width={LABEL + n * cell + 2}
            height={HEADER + n * cell + 2}
            className="mx-auto block"
            role="img"
            aria-label={`A grid of ${n} pictures by ${n} captions. Matching pairs are on the diagonal.`}
            onPointerLeave={(e) => {
              if (e.pointerType === 'mouse') setAt(null);
            }}
          >
            {captions.map((c, j) => (
              <text key={c} transform={`translate(${LABEL + (j + 0.5) * cell},${HEADER - 7}) rotate(-90)`} dy="0.35em" fontSize={11} fontWeight={reading?.[1] === j ? 700 : 500} fill={reading?.[1] === j ? 'var(--am-ink)' : 'var(--chart-text)'}>
                {captionOf(c)}
              </text>
            ))}
            {images.map((p, i) => {
              const s = Math.min(LABEL - 6, cell - 3);
              return (
                <svg key={p.concept} x={(LABEL - 6 - s) / 2} y={HEADER + i * cell + (cell - s) / 2} width={s} height={s}>
                  <Drawing picture={p} size={s} />
                </svg>
              );
            })}
            {values.map((row, i) =>
              row.map((v, j) => {
                const strength = view === 'similarity' ? Math.abs(v) : v;
                const box = { x: LABEL + j * cell + 1, y: HEADER + i * cell + 1, width: Math.max(0, cell - 2), height: Math.max(0, cell - 2), rx: Math.min(5, cell / 6) };
                return (
                  <g key={`${i}-${j}`} onPointerEnter={() => setAt([i, j])} onPointerDown={() => setAt([i, j])}>
                    <rect {...box} fill="var(--am-surface-2)" />
                    <rect {...box} fill={view !== 'similarity' ? C.violet : v >= 0 ? C.blue : C.red} fillOpacity={Math.min(1, 0.95 * strength)} />
                    {(i === j || (reading?.[0] === i && reading[1] === j)) && <rect {...box} fill="none" stroke="var(--am-ink)" strokeWidth={reading?.[0] === i && reading[1] === j ? 2.4 : 1.3} strokeOpacity={i === j ? 0.85 : 0.6} />}
                    {cell >= 36 && (
                      <text x={LABEL + (j + 0.5) * cell} y={HEADER + (i + 0.5) * cell} dy="0.35em" textAnchor="middle" fontSize={11} fontWeight={600} fill={strength > 0.6 ? '#fff' : 'var(--am-ink)'} className="tabular" pointerEvents="none">
                        {view === 'similarity' ? show(v).replace('0.', '.') : show(v)}
                      </text>
                    )}
                  </g>
                );
              }),
            )}
          </svg>
        )}
      </div>
      <p className="mt-2 min-h-8 text-center text-xs text-muted" aria-live="polite">
        {reading ? (
          <>
            Picture of a <strong className="text-ink">{captionOf(captions[reading[0]])}</strong>, caption <strong className="text-ink">“{captionOf(captions[reading[1]])}”</strong>: {view === 'similarity' ? 'similarity' : 'probability'} <strong className="tabular text-ink">{show(values[reading[0]][reading[1]])}</strong>
          </>
        ) : (
          { similarity: 'Outlined cells are the matching pairs. Point at a cell or tap it to read it.', rows: 'Each row adds up to 100%: which caption does this picture pick?', columns: 'Each column adds up to 100%: which picture does this caption pick?', pairs: 'Every pair is judged on its own, so rows needn’t add up to 100%.' }[view]
        )}
      </p>
    </div>
  );
}

/* ----------------------------------- Lab ------------------------------------ */

const STEPS = 600;
const PER_TICK = 4;
const PER_CONCEPT = 25;

type ScaleChoice = 'learned' | '1' | '10' | '100';

interface Point {
  step: number;
  loss: number;
  seen: number;
  fresh: number;
}

interface Run {
  key: string;
  model: ClipModel;
  rng: Random;
  step: number;
  smoothed: number | null;
  accuracy: number[];
  history: Point[];
}

const meanOver = (accuracy: readonly number[], concepts: readonly number[]) => concepts.reduce((s, c) => s + accuracy[c], 0) / concepts.length;

export function ImageTextLab(props: WidgetProps) {
  const [loss, setLoss] = useState<ClipLoss>('softmax');
  const [batch, setBatch] = useState(8);
  const [scale, setScale] = useState<ScaleChoice>('learned');
  const [mismatched, setMismatched] = useState(0);
  const [view, setView] = useState<View>('similarity');
  const [picked, setPicked] = useState(HELD_OUT[1]);
  const [another, setAnother] = useState(0);
  // Seed 10 is a typical set: new combinations lag behind the ones seen in training, then nearly catch up.
  const [seed, reroll] = useSeed(10);
  const [restarts, setRestarts] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [, setFrame] = useState(0);

  const world = useMemo(() => makeWorld(new Random(seed + 100)), [seed]);
  const album = useMemo(() => takeAlbum(world, PER_CONCEPT, new Random(seed + 200)), [world, seed]);
  // The batch on show stays the same while training draws a new one at every step.
  const captions = useMemo(() => new Random(seed + 300).shuffle(TRAINED).slice(0, batch).sort((a, b) => a - b), [seed, batch]);
  const images = useMemo(() => captions.map((c) => takePicture(world, c, new Random(seed + 400 + c))), [captions, world, seed]);

  const learnScale = scale === 'learned';
  const key = `${loss}|${batch}|${scale}|${mismatched}|${seed}|${restarts}`;
  const runRef = useRef<Run | null>(null);
  if (!runRef.current || runRef.current.key !== key) {
    // SigLIP starts at a scale of 10 and a bias of −10, because almost every pair in a batch is a mismatch. CLIP starts at 1/0.07.
    const start = learnScale ? (loss === 'sigmoid' ? 10 : 1 / 0.07) : Number(scale);
    const model = makeClip(new Random(seed + 500 + restarts), start, loss === 'sigmoid' ? -10 : 0);
    const accuracy = zeroShot(model, album);
    runRef.current = { key, model, rng: new Random(seed + 600), step: 0, smoothed: null, accuracy, history: [{ step: 0, loss: NaN, seen: meanOver(accuracy, TRAINED), fresh: meanOver(accuracy, HELD_OUT) }] };
  }
  const run = runRef.current;

  useEffect(() => setPlaying(true), [key]);

  useInterval(
    () => {
      const r = runRef.current;
      if (!r) return;
      for (let i = 0; i < PER_TICK && r.step < STEPS; i++) {
        const l = clipStep(r.model, world, { loss, batch, mismatched, learnScale, lr: 0.01 }, r.rng);
        r.smoothed = r.smoothed === null ? l : 0.9 * r.smoothed + 0.1 * l;
        r.step += 1;
      }
      r.accuracy = zeroShot(r.model, album);
      r.history.push({ step: r.step, loss: r.smoothed ?? NaN, seen: meanOver(r.accuracy, TRAINED), fresh: meanOver(r.accuracy, HELD_OUT) });
      if (r.step >= STEPS) setPlaying(false);
      setFrame((f) => f + 1);
    },
    playing ? 50 : null,
  );

  const finished = run.step >= STEPS;
  const now = run.history[run.history.length - 1];
  const s = Math.exp(run.model.logScale);
  const shownView: View = view === 'similarity' ? view : loss === 'sigmoid' ? 'pairs' : view === 'pairs' ? 'rows' : view;
  const sims = similarities(run.model, images, captions);
  let values = sims;
  if (shownView === 'rows') values = sims.map((row) => softmax(row.map((v) => s * v)));
  if (shownView === 'pairs') values = sims.map((row) => row.map((v) => sigmoid(s * v + run.model.bias)));
  if (shownView === 'columns') {
    const cols = captions.map((_, j) => softmax(sims.map((row) => s * row[j])));
    values = sims.map((row, i) => row.map((_, j) => cols[j][i]));
  }

  const subject = album[picked][another % PER_CONCEPT];
  const allCaptions = Array.from({ length: CONCEPT_COUNT }, (_, c) => c);
  const scores = captionScores(run.model, loss, subject, allCaptions);
  const ranked = allCaptions.slice().sort((a, b) => scores[b] - scores[a]);
  const top = ranked.slice(0, 4);

  const guess = Math.log(batch);
  const losses = run.history.map((h) => h.loss).filter(Number.isFinite);
  const lossTop = Math.max(0.5, 1.25 * guess, ...losses) * 1.06;
  const steps = run.history.map((h) => h.step);
  const plotH = props.compact ? 200 : 230;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Loss" value={Number.isFinite(now.loss) ? fmt(now.loss, 2) : '—'} sub={loss === 'softmax' ? `guessing: ln ${batch} = ${fmt(guess, 2)}` : 'summed over captions'} />
          <Stat label="Seen in training" value={pct(now.seen, 0)} sub="named correctly" tone={now.seen >= 0.9 ? 'good' : undefined} />
          <Stat label="New combinations" value={pct(now.fresh, 0)} sub="named correctly" tone={now.fresh >= 0.8 ? 'good' : undefined} />
          <Stat label={learnScale ? 'Learned scale' : 'Fixed scale'} value={fmt(s, 1)} sub="1 / temperature" />
        </>
      }
      controls={
        <>
          <Slider label="Pairs in a batch" value={batch} min={2} max={12} onChange={setBatch} hint="Each picture is compared with this many captions, and only one of them is its own." />
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Loss</div>
            <Segmented size="sm" value={loss} onChange={setLoss} options={[{ value: 'softmax', label: 'Softmax (CLIP)' }, { value: 'sigmoid', label: 'Sigmoid (SigLIP)' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Scale</div>
            <Segmented size="sm" value={scale} onChange={setScale} options={[{ value: 'learned', label: 'Learned' }, { value: '1', label: '1' }, { value: '10', label: '10' }, { value: '100', label: '100' }]} />
            <p className="mt-1.5 text-xs text-muted">Similarities are multiplied by this before the {loss === 'softmax' ? 'softmax' : 'sigmoid'}.</p>
          </div>
          <Slider label="Wrong captions in the data" value={mismatched} min={0} max={0.6} step={0.1} onChange={setMismatched} format={(v) => pct(v, 0)} hint="Web captions often have nothing to do with their picture." />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((x) => x + 1) : setPlaying((x) => !x))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Train again' : 'Train'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((x) => x + 1)} aria-label="Start training again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <RerollButton onClick={reroll} label="New pictures" />
          <span className="text-sm text-ink-soft">
            Step {run.step} of {STEPS}
          </span>
        </>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="One batch: pictures against captions">
          <Segmented
            size="sm"
            className="mb-3"
            value={shownView}
            onChange={setView}
            options={
              loss === 'softmax'
                ? [{ value: 'similarity', label: 'Similarity' }, { value: 'rows', label: 'Picture picks' }, { value: 'columns', label: 'Caption picks' }]
                : [{ value: 'similarity', label: 'Similarity' }, { value: 'pairs', label: 'Do they match?' }]
            }
          />
          {shownView === 'similarity' && (
            <Legend
              className="mb-0 justify-center"
              items={[
                { label: 'similar', color: C.blue, kind: 'box' },
                { label: 'opposite', color: C.red, kind: 'box' },
              ]}
            />
          )}
          <MatchMatrix values={values} view={shownView} images={images} captions={captions} />
        </ChartCard>
        <ChartCard title="Zero-shot: which of 16 captions fits?">
          <div className="grid grid-cols-4 gap-1.5">
            {allCaptions.map((c) => {
              const isNew = HELD_OUT.includes(c);
              return (
                <button
                  key={c}
                  type="button"
                  onClick={() => setPicked(c)}
                  aria-pressed={picked === c}
                  aria-label={`${captionOf(c)}${isNew ? ', never seen in training' : ''}: ${pct(run.accuracy[c], 0)} named correctly`}
                  className={cn('flex items-center justify-center gap-1 rounded-lg border py-1 sm:gap-1.5', isNew ? 'border-dashed border-warn' : 'border-line', picked === c && 'bg-surface-2 ring-2 ring-brand')}
                >
                  <Drawing picture={album[c][0]} size={24} className="shrink-0" />
                  <span className="tabular w-[1.95rem] text-left text-[11px] font-semibold text-ink-soft">{pct(run.accuracy[c], 0)}</span>
                </button>
              );
            })}
          </div>
          <div className="mt-2 text-xs text-muted">How often each kind of picture gets its own caption out of all 16. Dashed: combinations that never appeared in training.</div>
          <div className="mt-3 flex gap-3 rounded-xl bg-surface-2/60 p-3">
            <div className="shrink-0 space-y-1.5 text-center">
              <Drawing picture={subject} size={64} />
              <button type="button" onClick={() => setAnother((x) => x + 1)} className="text-xs font-semibold text-brand-ink hover:underline">
                Another
              </button>
            </div>
            <div className="min-w-0 flex-1 space-y-1.5">
              {top.map((c) => (
                <div key={c} className="grid grid-cols-[6.4rem_1fr_2.4rem] items-center gap-2 text-xs">
                  <span className={cn('truncate', c === picked ? 'font-bold text-ink' : 'text-muted')}>
                    {captionOf(c)}
                    {c === picked ? ' ✓' : ''}
                  </span>
                  <span className="h-2 overflow-hidden rounded-full bg-line">
                    <span className="block h-full rounded-full" style={{ width: pct(scores[c]), background: C.violet }} />
                  </span>
                  <span className="tabular text-right font-semibold text-ink-soft">{pct(scores[c], 0)}</span>
                </div>
              ))}
            </div>
          </div>
        </ChartCard>
        <ChartCard title="Pictures named correctly">
          <Plot
            height={plotH}
            xDomain={[0, STEPS]}
            yDomain={[0, 1.02]}
            xLabel="training step"
            yFormat={(v) => pct(v, 0)}
            legend={[
              { label: 'seen in training', color: C.blue },
              { label: 'new combinations', color: C.orange },
            ]}
            crosshair={(x) => {
              const h = run.history[nearestIndex(steps, x)];
              return h ? { x: h.step, title: `Step ${h.step}`, rows: [{ label: 'seen', value: pct(h.seen, 0), color: C.blue }, { label: 'new', value: pct(h.fresh, 0), color: C.orange }] } : null;
            }}
          >
            {(k) => (
              <>
                <HLine s={k} y={1 / CONCEPT_COUNT} label="guessing" />
                <Line s={k} points={run.history.map((h) => [h.step, h.seen] as const)} color={C.blue} />
                <Line s={k} points={run.history.map((h) => [h.step, h.fresh] as const)} color={C.orange} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="Training loss (smoothed)">
          <Plot
            height={plotH}
            xDomain={[0, STEPS]}
            yDomain={[0, lossTop]}
            xLabel="training step"
            yFormat={(v) => fmt(v, 1)}
            crosshair={(x) => {
              const h = run.history[nearestIndex(steps, x)];
              return h && Number.isFinite(h.loss) ? { x: h.step, title: `Step ${h.step}`, rows: [{ label: 'loss', value: fmt(h.loss, 2), color: C.violet }] } : null;
            }}
          >
            {(k) => (
              <>
                {loss === 'softmax' && <HLine s={k} y={guess} label="every caption equally likely" />}
                <Line s={k} points={run.history.filter((h) => Number.isFinite(h.loss)).map((h) => [h.step, h.loss] as const)} color={C.violet} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        A tiny stand-in for CLIP. The picture encoder doesn’t see pixels. It gets 20 numbers that mix the picture’s colour and shape with things captions never mention (size, tilt, position and background), plus noise, and must learn which to ignore. The caption encoder learns one vector per word and adds them up. Naming a picture uses no extra training: the most similar of the 16 captions wins. New combinations work here because colour and shape simply add up, both in the pictures and in the captions. Real images are messier. Adding up words also means this model couldn’t tell “a red circle on a blue square” from “a blue circle on a red square”, and CLIP itself often struggles with exactly that.
      </Note>
    </LabFrame>
  );
}
