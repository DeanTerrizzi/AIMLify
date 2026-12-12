import { useMemo, useState } from 'react';
import { Bars, C, Dots, Line, Plot, VLine } from '@/components/charts';
import { Segmented, Slider, Stat } from '@/components/ui';
import { fmt, niceNumber, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { laplace, laplace95, laplacePdf, ratesAt, rrEstimateSd, rrTruthProb, thresholdForSelection, thresholdForTpr, type GroupRates } from '@/lib/ml/responsible';
import { Random } from '@/lib/random';
import { histogram, linspace } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, str, type WidgetProps } from '../common';

/* ------------------------------ Fairness ------------------------------ */

type FairMode = 'single' | 'parity' | 'opportunity' | 'separate';

const FAIR_LABEL: Record<FairMode, string> = { single: 'One threshold', parity: 'Equal approval rates', opportunity: 'Equal opportunity', separate: 'Set each' };
const FAIR_HINT: Record<FairMode, string> = {
  single: 'Everyone with a score at least this high is approved, in both groups.',
  parity: "Group B's threshold is set so it approves the same share of applicants as group A.",
  opportunity: "Group B's threshold is set so the same share of people who would repay are approved.",
  separate: 'Choose a threshold for each group yourself.',
};
const N_A = 3600;
const N_B = 2400;
const BASE_A = 0.6;
const KAPPA = 4;
const BINS = 25;

interface Group {
  scores: number[];
  labels: number[];
}

/**
 * Scores drawn from a Beta distribution with mean `base`, and outcomes drawn as Bernoulli(score), so the scores
 * are calibrated in every group. A larger concentration bunches scores near the mean: a less informative model.
 */
function makeGroup(r: Random, n: number, base: number, concentration: number): Group {
  const scores: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = r.gamma(base * concentration);
    const s = x / (x + r.gamma((1 - base) * concentration));
    scores.push(s);
    labels.push(r.next() < s ? 1 : 0);
  }
  return { scores, labels };
}

const share = (v: number) => (Number.isFinite(v) ? pct(v, 0) : '—');

function gapStat(label: string, a: number, b: number) {
  const ok = Number.isFinite(a) && Number.isFinite(b);
  const gap = ok ? Math.abs(a - b) : NaN;
  return <Stat label={label} value={ok ? `${fmt(gap * 100, 1)} pp` : '—'} sub={`A ${share(a)} · B ${share(b)}`} tone={ok && gap < 0.02 ? 'good' : undefined} />;
}

function ScoreChart({ group, t, yMax, title, compact }: { group: Group; t: number; yMax: number; title: string; compact?: boolean }) {
  const n = group.scores.length;
  const repaid = histogram(group.scores.filter((_, i) => group.labels[i]), BINS, [0, 1]);
  const defaulted = histogram(group.scores.filter((_, i) => !group.labels[i]), BINS, [0, 1]);
  return (
    <ChartCard title={title}>
      <Plot
        height={compact ? 170 : 200}
        xDomain={[0, 1]}
        yDomain={[-yMax, yMax]}
        xLabel="score"
        yFormat={(v) => pct(Math.abs(v), 0)}
        legend={[
          { label: 'repaid', color: C.blue, kind: 'box' },
          { label: 'defaulted', color: C.orange, kind: 'box' },
        ]}
      >
        {(s) => (
          <>
            {t <= 1 && <Bars s={s} bars={[{ x0: Math.max(0, t), x1: 1, y: yMax }]} base={-yMax} color={C.green} opacity={0.1} gap={0} radius={0} />}
            <Bars s={s} bars={repaid.map((b) => ({ x0: b.x0, x1: b.x1, y: b.count / n }))} color={C.blue} gap={1} radius={2} />
            <Bars s={s} bars={defaulted.map((b) => ({ x0: b.x0, x1: b.x1, y: -b.count / n }))} color={C.orange} gap={1} radius={2} />
            {t <= 1 && <VLine s={s} x={t} label="approved →" />}
          </>
        )}
      </Plot>
    </ChartCard>
  );
}

const METRICS: { key: keyof GroupRates; label: string }[] = [
  { key: 'selection', label: 'Approved' },
  { key: 'tpr', label: 'TPR' },
  { key: 'fpr', label: 'FPR' },
  { key: 'ppv', label: 'PPV' },
  { key: 'accuracy', label: 'Accuracy' },
];

/** Lesson props: `mode` (single | parity | opportunity | separate). */
export function FairnessLab(props: WidgetProps) {
  const [mode, setMode] = useState<FairMode>(() => {
    const m = str(props, 'mode', 'single');
    return m in FAIR_LABEL ? (m as FairMode) : 'single';
  });
  const [tA, setTA] = useState(0.5);
  const [tManualB, setTManualB] = useState(0.5);
  const [baseB, setBaseB] = useState(0.4);
  const [qualityB, setQualityB] = useState(1);
  const [seed, reroll] = useSeed(7);

  const data = useMemo(() => ({ a: makeGroup(new Random(seed), N_A, BASE_A, KAPPA), b: makeGroup(new Random(seed + 1), N_B, baseB, KAPPA / qualityB) }), [seed, baseB, qualityB]);
  const ra = ratesAt(data.a.scores, data.a.labels, tA);
  const tB = mode === 'single' ? tA : mode === 'parity' ? thresholdForSelection(data.b.scores, ra.selection) : mode === 'opportunity' ? thresholdForTpr(data.b.scores, data.b.labels, ra.tpr) : tManualB;
  const rb = ratesAt(data.b.scores, data.b.labels, tB);

  const yMax = useMemo(() => {
    const peak = (g: Group) => {
      const n = g.scores.length;
      const pos = histogram(g.scores.filter((_, i) => g.labels[i]), BINS, [0, 1]);
      const neg = histogram(g.scores.filter((_, i) => !g.labels[i]), BINS, [0, 1]);
      return Math.max(...pos.map((b) => b.count / n), ...neg.map((b) => b.count / n));
    };
    return 1.1 * Math.max(peak(data.a), peak(data.b));
  }, [data]);

  const bars = METRICS.flatMap((m, i) => [
    { x0: i - 0.38, x1: i - 0.02, y: Number.isFinite(ra[m.key]) ? ra[m.key] : 0 },
    { x0: i + 0.02, x1: i + 0.38, y: Number.isFinite(rb[m.key]) ? rb[m.key] : 0 },
  ]);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          {gapStat('Approval gap', ra.selection, rb.selection)}
          {gapStat('TPR gap', ra.tpr, rb.tpr)}
          {gapStat('FPR gap', ra.fpr, rb.fpr)}
          {gapStat('PPV gap', ra.ppv, rb.ppv)}
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Thresholds</div>
            <Segmented size="sm" value={mode} onChange={setMode} options={(Object.keys(FAIR_LABEL) as FairMode[]).map((m) => ({ value: m, label: FAIR_LABEL[m] }))} />
          </div>
          <Slider label={mode === 'single' ? 'Threshold' : 'Threshold for group A'} value={tA} min={0.05} max={0.95} step={0.01} onChange={setTA} format={(v) => fmt(v, 2)} hint={FAIR_HINT[mode]} />
          {mode === 'separate' && <Slider label="Threshold for group B" value={tManualB} min={0.05} max={0.95} step={0.01} onChange={setTManualB} format={(v) => fmt(v, 2)} />}
          <Slider label="Group B's repayment rate" value={baseB} min={0.2} max={0.8} step={0.05} onChange={setBaseB} format={(v) => pct(v, 0)} hint={`Group A's is ${pct(BASE_A, 0)}.`} />
          <Slider label="Model quality for group B" value={qualityB} min={0.25} max={1} step={0.05} onChange={setQualityB} format={(v) => pct(v, 0)} hint="Lower bunches group B's scores together, as when the model has seen too little data about them." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New applicants" />}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ScoreChart group={data.a} t={tA} yMax={yMax} title={`Group A (${N_A.toLocaleString('en-US')} applicants) · threshold ${fmt(tA, 2)}`} compact={props.compact} />
        <ScoreChart group={data.b} t={tB} yMax={yMax} title={`Group B (${N_B.toLocaleString('en-US')} applicants) · threshold ${tB <= 1 ? fmt(tB, 2) : 'none'}`} compact={props.compact} />
      </div>
      <ChartCard title="Rates by group">
        <Plot
          height={props.compact ? 200 : 230}
          xDomain={[-0.5, METRICS.length - 0.5]}
          yDomain={[0, 1]}
          xTickValues={METRICS.map((_, i) => i)}
          xFormat={(v) => METRICS[Math.round(v)]?.label ?? ''}
          yFormat={(v) => pct(v, 0)}
          legend={[
            { label: 'group A', color: C.violet, kind: 'box' },
            { label: 'group B', color: C.aqua, kind: 'box' },
          ]}
        >
          {(s) => <Bars s={s} bars={bars} color={(_, i) => (i % 2 ? C.aqua : C.violet)} gap={0} radius={3} />}
        </Plot>
      </ChartCard>
      <Note>
        Applicants above the threshold are approved. TPR is the share of people who would repay that get approved; FPR is the share of people who would default that get approved; PPV is the share of approved people who repay. The scores are calibrated in both groups: of everyone scored 0.7, about 70% repay, whatever their group. Because the groups&apos; repayment rates differ, every choice of thresholds leaves some gap: closing one opens others. Equal true and false positive rates together usually can&apos;t be reached with one threshold per group; methods that achieve it randomise some decisions. Which gap matters most is a judgement about the harm each kind of error does.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Differential privacy ------------------------------ */

type DpMode = 'central' | 'local';

const PEOPLE = [100, 1000, 10000, 100000];
const TRUE_SHARE = 0.3;
const RUNS = 400;
const EPS_GRID = linspace(0.1, 5, 99);

/** 95% half-width of the estimated share, for n people and a per-question budget ε. */
function errorFor(mode: DpMode, n: number, eps: number): number {
  return mode === 'central' ? laplace95(1 / eps) / n : 1.96 * rrEstimateSd(n, eps);
}

/** Lesson props: `mode` (central | local). */
export function PrivacyLab(props: WidgetProps) {
  const [mode, setMode] = useState<DpMode>(() => (str(props, 'mode', 'central') as string) === 'local' ? 'local' : 'central');
  const [eps, setEps] = useState(1);
  const [n, setN] = useState(1000);
  const [k, setK] = useState(1);
  const [seed, reroll] = useSeed(5);
  const epsQ = eps / k;
  const b = 1 / epsQ;
  const p = rrTruthProb(epsQ);
  const half = errorFor(mode, n, epsQ);

  const releases = useMemo(() => {
    const r = new Random(seed);
    const yes = Math.round(TRUE_SHARE * n);
    return Array.from({ length: RUNS }, () => {
      if (mode === 'central') return (yes + laplace(r, b)) / n;
      let reported = 0;
      if (n <= 2000) {
        // Each person answers truthfully with probability p, and otherwise flips a fair coin.
        for (let i = 0; i < n; i++) if (r.next() < p ? i < yes : r.next() < 0.5) reported++;
      } else {
        // For large surveys the count of "yes" reports is very close to normal.
        reported = r.normal((yes * (1 + p)) / 2 + ((n - yes) * (1 - p)) / 2, Math.sqrt((n * (1 - p * p)) / 4));
      }
      return (reported / n - (1 - p) / 2) / p;
    });
  }, [seed, mode, n, b, p]);

  const w = Math.max(0.004, 2 * half);
  const bins = histogram(releases, 30, [TRUE_SHARE - w, TRUE_SHARE + w]);
  const binMax = Math.max(1, ...bins.map((x) => x.count));

  const curves = useMemo(() => {
    const line = (m: DpMode) => EPS_GRID.map((e) => [e, Math.log10(100 * errorFor(m, n, e / k))] as [number, number]);
    const central = line('central');
    const local = line('local');
    const all = [...central, ...local].map(([, v]) => v);
    return { central, local, lo: Math.floor(Math.min(...all)), hi: Math.ceil(Math.max(...all)) };
  }, [n, k]);

  const span = Math.max(4, 4 * b);
  const densityX = linspace(-span, 1 + span, 241);
  const peak = laplacePdf(0, 0, b) * 1.15;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="95% error" value={`±${fmt(half * 100, half * 100 < 1 ? 2 : 1)} pp`} sub="on the 30% share" tone="brand" />
          <Stat label="ε per question" value={fmt(epsQ, 2)} sub={k === 1 ? 'one question' : `${k} questions share ε`} />
          <Stat label="Max odds change" value={`×${fmt(Math.exp(eps), 2)}`} sub="for any one person" />
          {mode === 'central' ? <Stat label="Noise scale" value={fmt(b, 2)} sub="people, Laplace" /> : <Stat label="Truthful answers" value={pct(p, 0)} sub="the rest flip a coin" />}
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Who adds the noise?</div>
            <Segmented
              size="sm"
              value={mode}
              onChange={setMode}
              options={[
                { value: 'central', label: 'A trusted curator' },
                { value: 'local', label: 'Each person' },
              ]}
            />
          </div>
          <Slider label="Privacy budget ε" value={eps} min={0.1} max={5} step={0.1} onChange={setEps} format={(v) => fmt(v, 1)} hint="Smaller ε means stronger privacy and noisier answers." />
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">People in the survey</div>
            <Segmented size="sm" value={n} onChange={setN} options={PEOPLE.map((v) => ({ value: v, label: v.toLocaleString('en-US') }))} />
          </div>
          <Slider label="Questions answered" value={k} min={1} max={20} step={1} onChange={setK} hint="The budget ε is split evenly between the questions." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New noise" />}
    >
      <ChartCard title={`${RUNS} private releases of the share answering "yes" (truly 30%)`}>
        <Plot height={props.compact ? 180 : 210} xDomain={[TRUE_SHARE - w, TRUE_SHARE + w]} yDomain={[0, binMax * 1.15]} xLabel="released estimate" xFormat={(v) => pct(v, w < 0.02 ? 1 : 0)} yFormat={niceNumber}>
          {(s) => (
            <>
              <Bars s={s} bars={bins.map((x) => ({ x0: x.x0, x1: x.x1, y: x.count }))} color={C.blue} gap={1} radius={2} />
              <VLine s={s} x={TRUE_SHARE} label="truth" color={C.ink} />
            </>
          )}
        </Plot>
      </ChartCard>
      <div className="grid gap-4 md:grid-cols-2">
        <ChartCard title="95% error as ε changes">
          <Plot
            height={props.compact ? 200 : 230}
            xDomain={[0, 5]}
            yDomain={[curves.lo, curves.hi]}
            yTicks={Math.max(1, curves.hi - curves.lo)}
            xLabel="ε"
            yFormat={(v) => `${niceNumber(10 ** v)} pp`}
            legend={[
              { label: 'trusted curator', color: C.blue },
              { label: 'each person', color: C.orange },
            ]}
          >
            {(s) => (
              <>
                <Line s={s} points={curves.central} color={C.blue} width={2.2} />
                <Line s={s} points={curves.local} color={C.orange} width={2.2} />
                <Dots s={s} points={[[eps, Math.log10(100 * half)]]} color={mode === 'central' ? C.blue : C.orange} r={5} />
              </>
            )}
          </Plot>
        </ChartCard>
        {mode === 'central' ? (
          <ChartCard title="Released count, with and without you">
            <Plot
              height={props.compact ? 200 : 230}
              xDomain={[-span, 1 + span]}
              yDomain={[0, peak]}
              xLabel="released count − count without you"
              yFormat={(v) => fmt(v, 2)}
              legend={[
                { label: 'without you', color: C.blue },
                { label: 'with you', color: C.orange },
              ]}
            >
              {(s) => (
                <>
                  <Line s={s} points={densityX.map((x) => [x, laplacePdf(x, 0, b)] as [number, number])} color={C.blue} width={2.2} />
                  <Line s={s} points={densityX.map((x) => [x, laplacePdf(x, 1, b)] as [number, number])} color={C.orange} width={2.2} />
                </>
              )}
            </Plot>
          </ChartCard>
        ) : (
          <ChartCard title="Chance of reporting yes, for one question">
            <Plot height={props.compact ? 200 : 230} xDomain={[-0.5, 1.5]} yDomain={[0, 1]} xTickValues={[0, 1]} xFormat={(v) => (Math.round(v) === 0 ? 'truly yes' : 'truly no')} yFormat={(v) => pct(v, 0)}>
              {(s) => (
                <Bars
                  s={s}
                  bars={[
                    { x0: -0.3, x1: 0.3, y: (1 + p) / 2 },
                    { x0: 0.7, x1: 1.3, y: (1 - p) / 2 },
                  ]}
                  color={(_, i) => (i === 0 ? C.blue : C.orange)}
                  gap={0}
                />
              )}
            </Plot>
          </ChartCard>
        )}
      </div>
      <Note>
        Differential privacy limits how much any one person can change what&apos;s released: here an observer&apos;s odds about whether you&apos;re in the data, or how you answered, can shift by at most a factor of e<sup>ε</sup>. With a trusted curator, noise is added once to the total, so it doesn&apos;t grow with the number of people and big surveys are very accurate. When nobody is trusted, each person randomises their own answer, the noise adds up, and the error shrinks only with the square root of the number of people. Answering more questions splits the budget, so every answer gets noisier: the guarantee covers everything released together. Estimates can even fall below 0% or above 100%; you may clip them, since post-processing never weakens the guarantee.
      </Note>
    </LabFrame>
  );
}
