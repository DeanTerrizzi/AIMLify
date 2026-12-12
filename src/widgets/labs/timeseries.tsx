import { useMemo, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { Band, C, Dots, Line, Plot, VLine, extent } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { coverage, fitSmoothing, forecast, mae, makeSeries, maseScale, type ForecastMethod, type SeriesKind } from '@/lib/ml/timeseries';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';

/* -------------------------------- Forecasting -------------------------------- */

const N = 72;
const H = 12;
const M = 12;

const SERIES_LABEL: Record<SeriesKind, string> = { seasonal: 'Trend + season', level: 'Flat', walk: 'Random walk' };
const METHOD_LABEL: Record<ForecastMethod, string> = { naive: 'Naive', snaive: 'Seasonal naive', ses: 'Exp. smoothing', holt: 'Holt', hw: 'Holt-Winters' };

export function ForecastingLab(props: WidgetProps) {
  const [kind, setKind] = useState<SeriesKind>(str<SeriesKind>(props, 'series', 'seasonal'));
  const [method, setMethod] = useState<ForecastMethod>(str<ForecastMethod>(props, 'method', 'ses'));
  const [noise, setNoise] = useState(num(props, 'noise', 3));
  const [alpha, setAlpha] = useState(num(props, 'alpha', 0.3));
  const [beta, setBeta] = useState(0.1);
  const [gamma, setGamma] = useState(0.1);
  const [showFitted, setShowFitted] = useState(false);
  const [seed, reroll] = useSeed(11);

  const y = useMemo(() => makeSeries(kind, N, noise, new Random(seed)), [kind, noise, seed]);
  const train = y.slice(0, N - H);
  const test = y.slice(N - H);
  const fc = useMemo(() => forecast(y.slice(0, N - H), method, { alpha, beta, gamma }, H, M), [y, method, alpha, beta, gamma]);
  const err = mae(test, fc.forecast);
  const mase = err / maseScale(train, M);
  const cover = coverage(test, fc.lower, fc.upper);

  const months = y.map((_, t) => t);
  const futureXs = test.map((_, i) => N - H + i);
  const yDomain = extent([...y, ...fc.lower, ...fc.upper], 0.06);
  const fittedPts = fc.fitted.flatMap((v, t) => (Number.isNaN(v) ? [] : [[t, v] as const]));

  const fit = () => {
    const p = fitSmoothing(train, method, M);
    setAlpha(p.alpha);
    setBeta(p.beta);
    setGamma(p.gamma);
  };
  const smoothing = method === 'ses' || method === 'holt' || method === 'hw';

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Holdout MAE" value={fmt(err, 1)} sub="last 12 months" />
          <Stat label="MASE" value={fmt(mase, 2)} sub="vs seasonal naive" tone={mase < 1 ? 'good' : 'bad'} />
          <Stat label="80% interval" value={pct(cover, 0)} sub="of holdout inside" />
          <Stat label="One-step σ" value={fmt(fc.sigma, 2)} sub="in-sample errors" />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Series</div>
            <Segmented size="sm" value={kind} onChange={setKind} options={(Object.keys(SERIES_LABEL) as SeriesKind[]).map((k) => ({ value: k, label: SERIES_LABEL[k] }))} />
          </div>
          <Slider label="Noise" value={noise} min={1} max={8} step={0.5} onChange={setNoise} format={(v) => fmt(v, 1)} />
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Method</div>
            <Segmented size="sm" value={method} onChange={setMethod} options={(Object.keys(METHOD_LABEL) as ForecastMethod[]).map((k) => ({ value: k, label: METHOD_LABEL[k] }))} />
          </div>
          {smoothing && <Slider label="Level weight α" value={alpha} min={0.05} max={1} step={0.05} onChange={setAlpha} format={(v) => fmt(v, 2)} hint="How strongly the level follows each new observation." />}
          {(method === 'holt' || method === 'hw') && <Slider label="Trend weight β" value={beta} min={0} max={1} step={0.1} onChange={setBeta} format={(v) => fmt(v, 1)} hint="How quickly the estimated trend adapts." />}
          {method === 'hw' && <Slider label="Season weight γ" value={gamma} min={0} max={1} step={0.1} onChange={setGamma} format={(v) => fmt(v, 1)} hint="How quickly the seasonal pattern adapts." />}
          <Toggle checked={showFitted} onChange={setShowFitted} label="Show one-step forecasts" />
        </>
      }
      actions={
        <>
          {smoothing && (
            <Button variant="secondary" size="sm" onClick={fit}>
              <Sparkles className="h-4 w-4" /> Fit weights
            </Button>
          )}
          <RerollButton onClick={reroll} label="New series" />
        </>
      }
    >
      <ChartCard title={`${METHOD_LABEL[method]}: 12-month forecast with an 80% interval`}>
        <Plot
          height={280}
          xDomain={[0, N - 1]}
          yDomain={yDomain}
          xLabel="month"
          xTickValues={[0, 12, 24, 36, 48, 60, 71]}
          yFormat={(v) => fmt(v, 0)}
          legend={[
            { label: 'actual', color: C.ink },
            { label: 'held out', color: C.muted, kind: 'dot' },
            { label: 'forecast', color: C.orange },
            { label: '80% interval', color: C.orange, kind: 'box' },
            ...(showFitted ? [{ label: 'one-step forecasts', color: C.aqua, dashed: true }] : []),
          ]}
          ariaLabel="Monthly series with a forecast for the last twelve months"
        >
          {(s) => (
            <>
              <Band s={s} xs={futureXs} lower={fc.lower} upper={fc.upper} color={C.orange} opacity={0.16} />
              <VLine s={s} x={N - H - 0.5} label="forecast starts" />
              <Line s={s} xs={months.slice(0, N - H)} ys={train} color={C.ink} width={1.8} />
              {showFitted && <Line s={s} points={fittedPts} color={C.aqua} width={1.5} dashed />}
              <Dots s={s} points={test.map((v, i) => [N - H + i, v] as const)} color={C.muted} r={3} />
              <Line s={s} points={[[N - H - 1, train[train.length - 1]] as const, ...fc.forecast.map((v, i) => [N - H + i, v] as const)]} color={C.orange} width={2.2} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        The model sees the first five years and forecasts the sixth, which is held out. The naive forecast repeats the last value, and seasonal naive repeats the same month last year. Exponential smoothing keeps a running level that moves part of the way (α) towards each new observation. Holt adds a trend, and Holt-Winters adds a seasonal pattern, each with its own weight. MASE divides the holdout error by the in-sample error of the seasonal naive forecast, so values below 1 beat that simple baseline. The interval comes from the one-step errors and widens with the horizon.
      </Note>
    </LabFrame>
  );
}
