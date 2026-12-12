import { useMemo, useState } from 'react';
import { C, Dots, HLine, Line, Plot, VLine, extent } from '@/components/charts';
import { Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { GENRES, alsFactorise, makeRatings, predictRating, splitRatings } from '@/lib/ml/recsys';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';
import { CellGrid } from './viz';

/* --------------------------- Matrix factorisation --------------------------- */

const USERS = 30;
const ITEMS = 20;
const MAX_ITERS = 20;
const LAMBDAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30];
const GENRE_COLOR = [C.red, C.magenta, C.yellow, C.blue];

/** Opacity for a rating: faint for 1, solid for 5. */
const shade = (r: number) => 0.12 + (0.88 * (Math.min(5, Math.max(1, r)) - 1)) / 4;

export function MatrixFactorizationLab(props: WidgetProps) {
  const [observed, setObserved] = useState(num(props, 'observed', 0.5));
  const [rank, setRank] = useState(num(props, 'rank', 2));
  const [lambdaIndex, setLambdaIndex] = useState(num(props, 'lambdaIndex', 4));
  const [iters, setIters] = useState(MAX_ITERS);
  const [showTruth, setShowTruth] = useState(false);
  const [seed, reroll] = useSeed(5);
  const lambda = LAMBDAS[lambdaIndex];

  const data = useMemo(() => makeRatings(USERS, ITEMS, new Random(seed)), [seed]);
  const split = useMemo(() => splitRatings(USERS, ITEMS, observed, new Random(seed + 1)), [seed, observed]);
  const full = useMemo(() => alsFactorise(data.ratings, split, rank, lambda, MAX_ITERS, new Random(seed + 2)), [data, split, rank, lambda, seed]);
  const model = useMemo(() => (iters === MAX_ITERS ? full : alsFactorise(data.ratings, split, rank, lambda, iters, new Random(seed + 2))), [full, iters, data, split, rank, lambda, seed]);

  const now = full.history[iters];
  const trainCount = split.train.flat().filter(Boolean).length;
  const testCount = split.test.flat().filter(Boolean).length;
  const left = data.ratings.map((row, u) => row.map((r, i) => (showTruth || split.train[u][i] ? shade(r) : 0)));
  const predicted = data.ratings.map((row, u) => row.map((_, i) => shade(predictRating(model, u, i))));
  const curveMax = Math.max(full.baseline * 1.25, ...full.history.slice(1).map((h) => Math.min(h.test, full.baseline * 2.5)));
  const points = model.Q.map((q, i) => ({ x: q[0], y: rank > 1 ? q[1] : 0, g: data.genre[i] }));
  const ext = extent([...points.map((p) => p.x), ...points.map((p) => p.y), 0], 0.15);
  const lim = Math.max(Math.abs(ext[0]), Math.abs(ext[1]), 0.1);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Test RMSE" value={fmt(now.test, 2)} sub={`mean only: ${fmt(full.baseline, 2)}`} tone={now.test < 0.85 * full.baseline ? 'good' : now.test > full.baseline ? 'bad' : undefined} />
          <Stat label="Train RMSE" value={fmt(now.train, 2)} sub="on known ratings" />
          <Stat label="Training ratings" value={trainCount} sub={`plus ${testCount} held out`} />
          <Stat label="Parameters" value={(USERS + ITEMS) * rank} sub="user + film factors" />
        </>
      }
      controls={
        <>
          <Slider label="Ratings known" value={observed} min={0.1} max={0.8} step={0.05} onChange={setObserved} format={(v) => pct(v, 0)} hint="Share of the 600 user–film ratings the system has seen (a fifth of them are held out for testing)." />
          <Slider label="Rank k" value={rank} min={1} max={5} onChange={setRank} hint="How many hidden taste dimensions each user and film gets." />
          <Slider label="Penalty λ" value={lambdaIndex} min={0} max={LAMBDAS.length - 1} onChange={setLambdaIndex} format={(i) => String(LAMBDAS[i])} hint="L2 regularisation on the factors: larger values pull predictions towards the average rating." />
          <Slider label="ALS iterations" value={iters} min={0} max={MAX_ITERS} onChange={setIters} />
          <Toggle checked={showTruth} onChange={setShowTruth} label="Show every true rating" />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New users" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Error as ALS runs">
          <Plot
            height={220}
            xDomain={[0, MAX_ITERS]}
            yDomain={[0, curveMax]}
            xLabel="iteration"
            yFormat={(v) => fmt(v, 1)}
            legend={[
              { label: 'train', color: C.blue },
              { label: 'test', color: C.orange },
              { label: 'predict the mean', color: C.muted, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={full.baseline} color={C.muted} />
                <VLine s={s} x={iters} />
                <Line s={s} points={full.history.map((h, t) => [t, Math.min(h.train, curveMax)] as const)} color={C.blue} />
                <Line s={s} points={full.history.map((h, t) => [t, Math.min(h.test, curveMax)] as const)} color={C.orange} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title={rank > 1 ? 'Film factors (first two dimensions)' : 'Film factors (one dimension)'}>
          <Plot
            height={220}
            xDomain={[-lim, lim]}
            yDomain={[-lim, lim]}
            xFormat={(v) => fmt(v, 1)}
            yFormat={(v) => fmt(v, 1)}
            legend={GENRES.map((g, i) => ({ label: g, color: GENRE_COLOR[i], kind: 'dot' as const }))}
          >
            {(s) => (
              <>
                {GENRES.map((_, g) => (
                  <Dots key={g} s={s} points={points.filter((p) => p.g === g).map((p) => [p.x, p.y] as const)} color={GENRE_COLOR[g]} r={4.5} />
                ))}
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <ChartCard title="Users × films: darker means a higher rating">
        <div className="flex flex-wrap gap-6">
          <div>
            <div className="mb-2 text-xs font-semibold text-ink-soft">{showTruth ? 'All true ratings' : 'Known ratings (training set)'}</div>
            <CellGrid values={left} size={11} color={C.violet} highlight={(u, i) => showTruth && split.test[u][i]} />
          </div>
          <div>
            <div className="mb-2 text-xs font-semibold text-ink-soft">Predicted ratings</div>
            <CellGrid values={predicted} size={11} color={C.violet} highlight={(u, i) => split.test[u][i]} />
          </div>
        </div>
        <div className="mt-2 text-xs text-muted">Rows are users and columns are films. Outlined cells are held-out ratings the model never saw.</div>
      </ChartCard>
      <Note>
        Every user and every film gets a vector of k numbers, and a predicted rating is the average rating plus the dot product of the two vectors. Alternating least squares fits them on the known ratings only: fix the film vectors and solve a small ridge regression for each user, then fix the users and solve for each film, and repeat. The hidden pattern here has two dimensions (action against romance, comedy against drama), so the film factors of each genre cluster together once the model works, in directions that are arbitrary because any rotation of the factors gives the same predictions.
      </Note>
    </LabFrame>
  );
}
