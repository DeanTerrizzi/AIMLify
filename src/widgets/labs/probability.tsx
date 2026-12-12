import { useMemo, useState } from 'react';
import { Band, Bars, C, HLine, Line, nearestIndex, Plot, SERIES, Area } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { Markdown } from '@/components/Markdown';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { lgamma, logChoose } from '@/lib/mathx';
import { Random } from '@/lib/random';
import { excessKurtosis, histogram, mean, normPdf, skewness, std } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';

/* --------------------------- Law of large numbers --------------------------- */

export function CoinFlips(props: WidgetProps) {
  const [p, setP] = useState(num(props, 'p', 0.5));
  const [n, setN] = useState(num(props, 'n', 1000));
  const [paths, setPaths] = useState(num(props, 'paths', 5));
  const [seed, reroll] = useSeed();

  const data = useMemo(() => {
    const rng = new Random(seed);
    // sample positions: dense early, geometric later
    const idx: number[] = [];
    for (let k = 1; k <= n; k = k < 60 ? k + 1 : Math.ceil(k * 1.03)) idx.push(k);
    if (idx[idx.length - 1] !== n) idx.push(n);
    const series = Array.from({ length: paths }, () => {
      let heads = 0;
      const out: number[] = [];
      let j = 0;
      for (let k = 1; k <= n; k++) {
        heads += rng.bernoulli(p);
        if (k === idx[j]) {
          out.push(heads / k);
          j++;
        }
      }
      return out;
    });
    const se = idx.map((k) => Math.sqrt((p * (1 - p)) / k));
    return { idx, series, upper: se.map((s) => Math.min(1, p + 1.96 * s)), lower: se.map((s) => Math.max(0, p - 1.96 * s)) };
  }, [p, n, paths, seed]);

  const finals = data.series.map((s) => s[s.length - 1]);
  const theorySE = Math.sqrt((p * (1 - p)) / n);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="True probability" value={pct(p, 0)} />
          <Stat label={`Average after ${n.toLocaleString()} flips`} value={pct(finals[0] ?? 0, 2)} sub="first sequence" />
          <Stat label="Worst error across sequences" value={pct(Math.max(...finals.map((f) => Math.abs(f - p))), 2)} />
          <Stat label="Theory: standard error" value={pct(theorySE, 2)} sub="√(p(1−p)/n)" />
        </>
      }
      controls={
        <>
          <Slider label="Probability of heads" value={p} min={0.05} max={0.95} step={0.01} onChange={setP} format={(v) => pct(v, 0)} />
          <Slider label="Number of flips" value={n} min={10} max={5000} step={10} onChange={setN} format={(v) => v.toLocaleString()} />
          <Slider label="Sequences" value={paths} min={1} max={8} onChange={setPaths} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="Flip again" />}
    >
      <ChartCard title="Running proportion of heads">
        <Plot
          height={props.compact ? 260 : 340}
          xDomain={[1, n]}
          yDomain={[0, 1]}
          xLabel="Number of flips"
          yFormat={(v) => `${Math.round(v * 100)}%`}
          legend={[
            ...data.series.slice(0, 8).map((_, i) => ({ label: `Sequence ${i + 1}`, color: SERIES[i] })),
            { label: '95% band around p', color: 'var(--am-faint)', kind: 'box' as const },
          ]}
          crosshair={(x) => {
            const i = nearestIndex(data.idx, x);
            if (i < 0) return null;
            return {
              x: data.idx[i],
              title: `After ${data.idx[i].toLocaleString()} flips`,
              rows: data.series.map((s, k) => ({ label: `Sequence ${k + 1}`, value: pct(s[i], 1), color: SERIES[k] })),
            };
          }}
        >
          {(s) => (
            <>
              <Band s={s} xs={data.idx} lower={data.lower} upper={data.upper} color="var(--am-faint)" opacity={0.16} />
              <HLine s={s} y={p} label={`p = ${pct(p, 0)}`} />
              {data.series.map((ys, i) => (
                <Line key={i} s={s} xs={data.idx} ys={ys} color={SERIES[i]} />
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>The shaded band is p ± 1.96·√(p(1−p)/n): about 95% of sequences sit inside it at any n. It narrows like 1/√n — to halve the error you need four times as many flips.</Note>
    </LabFrame>
  );
}

/* --------------------------- Central limit theorem -------------------------- */

const CLT_DISTS = {
  uniform: { label: 'Uniform', mean: 0.5, sd: Math.sqrt(1 / 12), sample: (r: Random) => r.next() },
  exponential: { label: 'Exponential', mean: 1, sd: 1, sample: (r: Random) => r.exponential(1) },
  bernoulli: { label: 'Coin (p = 0.2)', mean: 0.2, sd: 0.4, sample: (r: Random) => r.bernoulli(0.2) },
  die: { label: 'Die roll', mean: 3.5, sd: Math.sqrt(35 / 12), sample: (r: Random) => r.dice(6) },
  bimodal: { label: 'Bimodal', mean: 0, sd: Math.sqrt(4.25), sample: (r: Random) => (r.next() < 0.5 ? -2 : 2) + r.normal(0, 0.5) },
} as const;
type CltDist = keyof typeof CLT_DISTS;

export function CLT(props: WidgetProps) {
  const [dist, setDist] = useState<CltDist>(str(props, 'dist', 'exponential') as CltDist);
  const [n, setN] = useState(num(props, 'n', 5));
  const [samples, setSamples] = useState(num(props, 'samples', 4000));
  const [seed, reroll] = useSeed();
  const d = CLT_DISTS[dist];

  const res = useMemo(() => {
    const rng = new Random(seed);
    const means = new Float64Array(samples);
    for (let i = 0; i < samples; i++) {
      let sum = 0;
      for (let k = 0; k < n; k++) sum += d.sample(rng);
      means[i] = sum / n;
    }
    const se = d.sd / Math.sqrt(n);
    const lo = d.mean - 4.2 * se;
    const hi = d.mean + 4.2 * se;
    const bins = histogram(means, dist === 'bernoulli' || dist === 'die' ? Math.min(60, n * (dist === 'die' ? 5 : 1) + 1) : 50, [lo, hi]);
    const curve: [number, number][] = [];
    for (let i = 0; i <= 160; i++) {
      const x = lo + ((hi - lo) * i) / 160;
      curve.push([x, normPdf((x - d.mean) / se) / se]);
    }
    return { means, bins, curve, se, lo, hi };
  }, [d, dist, n, samples, seed]);

  const yMax = Math.max(...res.bins.map((b) => b.density), ...res.curve.map((c) => c[1])) * 1.08;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Mean of sample means" value={fmt(mean(res.means), 3)} sub={`theory ${fmt(d.mean, 3)}`} />
          <Stat label="Std. dev. of means" value={fmt(std(res.means), 3)} sub={`theory σ/√n = ${fmt(res.se, 3)}`} />
          <Stat label="Skewness" value={fmt(skewness(res.means), 2)} sub="normal = 0" />
          <Stat label="Excess kurtosis" value={fmt(excessKurtosis(res.means), 2)} sub="normal = 0" />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Underlying distribution</div>
            <Segmented size="sm" value={dist} onChange={setDist} options={Object.entries(CLT_DISTS).map(([k, v]) => ({ value: k as CltDist, label: v.label }))} />
          </div>
          <Slider label="Sample size n" value={n} min={1} max={60} onChange={setN} />
          <Slider label="Number of samples" value={samples} min={200} max={20000} step={200} onChange={setSamples} format={(v) => v.toLocaleString()} />
        </>
      }
      actions={<RerollButton onClick={reroll} />}
    >
      <ChartCard title={`Distribution of the average of ${n} draws`}>
        <Plot
          height={props.compact ? 260 : 340}
          xDomain={[res.lo, res.hi]}
          yDomain={[0, yMax]}
          xLabel="Sample mean"
          yLabel="Density"
          legend={[
            { label: 'Simulated sample means', color: C.blue, kind: 'box' },
            { label: 'Normal approximation', color: C.orange },
          ]}
        >
          {(s) => (
            <>
              <Bars s={s} bars={res.bins.map((b) => ({ x0: b.x0, x1: b.x1, y: b.density }))} color={C.blue} opacity={0.85} gap={res.bins.length > 45 ? 1 : 2} />
              <Line s={s} points={res.curve} color={C.orange} width={2.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Each bar counts how often the average of {n} independent draws landed there. As n grows the histogram hugs the orange normal curve with standard deviation σ/√n — no matter how un-normal the original distribution is.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Bayes' theorem ------------------------------ */

export function Bayes(props: WidgetProps) {
  const [prev, setPrev] = useState(num(props, 'prevalence', 0.01));
  const [sens, setSens] = useState(num(props, 'sensitivity', 0.95));
  const [spec, setSpec] = useState(num(props, 'specificity', 0.95));
  const N = 1000;
  const sick = prev * N;
  const tp = sick * sens;
  const fn = sick - tp;
  const fp = (N - sick) * (1 - spec);
  const tn = N - sick - fp;
  const ppv = (prev * sens) / (prev * sens + (1 - prev) * (1 - spec));
  const npv = ((1 - prev) * spec) / ((1 - prev) * spec + prev * (1 - sens));

  // Integer counts for the dot grid (largest-remainder rounding).
  const raw = [tp, fn, fp, tn];
  const floors = raw.map(Math.floor);
  let left = N - floors.reduce((a, b) => a + b, 0);
  const order = raw.map((v, i) => [v - Math.floor(v), i] as const).sort((a, b) => b[0] - a[0]);
  for (const [, i] of order) {
    if (left <= 0) break;
    floors[i]++;
    left--;
  }
  const cats = [
    { label: 'Sick, test positive (true positive)', color: C.red, count: floors[0] },
    { label: 'Sick, test negative (false negative)', color: C.yellow, count: floors[1] },
    { label: 'Healthy, test positive (false positive)', color: C.blue, count: floors[2] },
    { label: 'Healthy, test negative (true negative)', color: 'var(--am-line-strong)', count: floors[3] },
  ];
  const dots: string[] = [];
  cats.forEach((c) => {
    for (let i = 0; i < c.count; i++) dots.push(c.color);
  });

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="P(sick | positive test)" value={pct(ppv, 1)} tone="brand" sub="the posterior" />
          <Stat label="P(healthy | negative test)" value={pct(npv, 2)} />
          <Stat label="Positives that are real" value={`${floors[0]} of ${floors[0] + floors[2]}`} />
          <Stat label="Prior (prevalence)" value={pct(prev, prev < 0.01 ? 2 : 1)} />
        </>
      }
      controls={
        <>
          <Slider label="Prevalence (prior)" value={prev} min={0.001} max={0.5} step={0.001} onChange={setPrev} format={(v) => pct(v, v < 0.01 ? 1 : 0)} />
          <Slider label="Sensitivity P(+ | sick)" value={sens} min={0.5} max={0.999} step={0.001} onChange={setSens} format={(v) => pct(v, 1)} />
          <Slider label="Specificity P(− | healthy)" value={spec} min={0.5} max={0.999} step={0.001} onChange={setSpec} format={(v) => pct(v, 1)} />
        </>
      }
    >
      <ChartCard title="1,000 people, one test">
        <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          {cats.map((c) => (
            <span key={c.label} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: c.color }} />
              {c.label}: <b className="tabular text-ink">{c.count}</b>
            </span>
          ))}
        </div>
        <div className="grid gap-[3px]" style={{ gridTemplateColumns: 'repeat(50, minmax(0, 1fr))' }}>
          {dots.map((color, i) => (
            <span key={i} className="aspect-square rounded-full transition-colors duration-300" style={{ background: color }} />
          ))}
        </div>
      </ChartCard>
      <div className="rounded-2xl border border-line bg-surface-2/50 px-4 py-3">
        <Markdown small>{String.raw`$$\begin{aligned} P(\text{sick}\mid +) &= \frac{P(+\mid\text{sick})\,P(\text{sick})}{P(+)} \\[0.8em] &= \frac{${fmt(sens, 3)} \times ${fmt(prev, 3)}}{${fmt(sens, 3)} \times ${fmt(prev, 3)} + ${fmt(1 - spec, 3)} \times ${fmt(1 - prev, 3)}} \\[0.8em] &= ${fmt(ppv, 3)} \end{aligned}$$`}</Markdown>
      </div>
    </LabFrame>
  );
}

/* --------------------------- Distribution explorer -------------------------- */

type DistKey = 'normal' | 'student' | 'lognormal' | 'exponential' | 'binomial' | 'poisson' | 'uniform';

function tPdf(x: number, nu: number) {
  return Math.exp(lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI) - ((nu + 1) / 2) * Math.log(1 + (x * x) / nu));
}

export function Distributions(props: WidgetProps) {
  const [dist, setDist] = useState<DistKey>(str(props, 'dist', 'normal') as DistKey);
  const [a, setA] = useState(0); // generic parameter 1
  const [b, setB] = useState(1); // generic parameter 2
  const [compareNormal, setCompareNormal] = useState(true);

  const cfg = useMemo(() => {
    switch (dist) {
      case 'normal':
        return { p1: { label: 'Mean μ', min: -3, max: 3, step: 0.1 }, p2: { label: 'Std. dev. σ', min: 0.2, max: 3, step: 0.05 }, discrete: false };
      case 'student':
        return { p1: null, p2: { label: 'Degrees of freedom ν', min: 1, max: 30, step: 1 }, discrete: false };
      case 'lognormal':
        return { p1: { label: 'μ (of log)', min: -1, max: 1.5, step: 0.05 }, p2: { label: 'σ (of log)', min: 0.1, max: 1.5, step: 0.05 }, discrete: false };
      case 'exponential':
        return { p1: null, p2: { label: 'Rate λ', min: 0.2, max: 4, step: 0.1 }, discrete: false };
      case 'binomial':
        return { p1: { label: 'Trials n', min: 1, max: 100, step: 1 }, p2: { label: 'Success prob. p', min: 0.01, max: 0.99, step: 0.01 }, discrete: true };
      case 'poisson':
        return { p1: null, p2: { label: 'Rate λ', min: 0.2, max: 30, step: 0.1 }, discrete: true };
      case 'uniform':
        return { p1: { label: 'Lower a', min: -3, max: 2, step: 0.1 }, p2: { label: 'Width b − a', min: 0.2, max: 6, step: 0.1 }, discrete: false };
    }
  }, [dist]);

  const choose = (k: DistKey) => {
    setDist(k);
    const defaults: Record<DistKey, [number, number]> = { normal: [0, 1], student: [0, 3], lognormal: [0, 0.5], exponential: [0, 1], binomial: [20, 0.3], poisson: [0, 4], uniform: [0, 1] };
    setA(defaults[k][0]);
    setB(defaults[k][1]);
  };

  const model = useMemo(() => {
    const pts: [number, number][] = [];
    let moments = { mean: 0, variance: 0, skew: 0, kurt: 0 };
    let domain: [number, number] = [-4, 4];
    let bars: { x0: number; x1: number; y: number }[] = [];
    switch (dist) {
      case 'normal': {
        domain = [Math.min(-4, a - 4 * b), Math.max(4, a + 4 * b)];
        for (let i = 0; i <= 300; i++) {
          const x = domain[0] + ((domain[1] - domain[0]) * i) / 300;
          pts.push([x, normPdf((x - a) / b) / b]);
        }
        moments = { mean: a, variance: b * b, skew: 0, kurt: 0 };
        break;
      }
      case 'student': {
        domain = [-6, 6];
        for (let i = 0; i <= 300; i++) {
          const x = -6 + (12 * i) / 300;
          pts.push([x, tPdf(x, b)]);
        }
        moments = { mean: b > 1 ? 0 : NaN, variance: b > 2 ? b / (b - 2) : Infinity, skew: b > 3 ? 0 : NaN, kurt: b > 4 ? 6 / (b - 4) : Infinity };
        break;
      }
      case 'lognormal': {
        const m = Math.exp(a + (b * b) / 2);
        const sd = Math.sqrt((Math.exp(b * b) - 1) * Math.exp(2 * a + b * b));
        domain = [0, m + 4 * sd];
        for (let i = 1; i <= 300; i++) {
          const x = (domain[1] * i) / 300;
          pts.push([x, Math.exp(-((Math.log(x) - a) ** 2) / (2 * b * b)) / (x * b * Math.sqrt(2 * Math.PI))]);
        }
        const e2 = Math.exp(b * b);
        moments = { mean: m, variance: sd * sd, skew: (e2 + 2) * Math.sqrt(e2 - 1), kurt: e2 ** 4 + 2 * e2 ** 3 + 3 * e2 ** 2 - 6 };
        break;
      }
      case 'exponential': {
        domain = [0, 6 / b];
        for (let i = 0; i <= 300; i++) {
          const x = (domain[1] * i) / 300;
          pts.push([x, b * Math.exp(-b * x)]);
        }
        moments = { mean: 1 / b, variance: 1 / (b * b), skew: 2, kurt: 6 };
        break;
      }
      case 'binomial': {
        const n = Math.round(a);
        domain = [-0.5, n + 0.5];
        for (let k = 0; k <= n; k++) bars.push({ x0: k - 0.4, x1: k + 0.4, y: Math.exp(logChoose(n, k) + k * Math.log(b) + (n - k) * Math.log(1 - b)) });
        const v = n * b * (1 - b);
        moments = { mean: n * b, variance: v, skew: (1 - 2 * b) / Math.sqrt(v), kurt: (1 - 6 * b * (1 - b)) / v };
        break;
      }
      case 'poisson': {
        const kmax = Math.ceil(b + 5 * Math.sqrt(b) + 3);
        domain = [-0.5, kmax + 0.5];
        for (let k = 0; k <= kmax; k++) bars.push({ x0: k - 0.4, x1: k + 0.4, y: Math.exp(k * Math.log(b) - b - lgamma(k + 1)) });
        moments = { mean: b, variance: b, skew: 1 / Math.sqrt(b), kurt: 1 / b };
        break;
      }
      case 'uniform': {
        const lo = a;
        const hi = a + b;
        domain = [lo - 1, hi + 1];
        pts.push([domain[0], 0], [lo, 0], [lo, 1 / b], [hi, 1 / b], [hi, 0], [domain[1], 0]);
        moments = { mean: (lo + hi) / 2, variance: (b * b) / 12, skew: 0, kurt: -1.2 };
        break;
      }
    }
    if (!cfg.discrete && pts.length) bars = [];
    return { pts, bars, moments, domain };
  }, [dist, a, b, cfg.discrete]);

  const normalOverlay = useMemo(() => {
    if (!compareNormal || dist === 'uniform') return null;
    const mu = Number.isFinite(model.moments.mean) ? model.moments.mean : 0;
    const sd = Number.isFinite(model.moments.variance) ? Math.sqrt(model.moments.variance) : 1;
    const out: [number, number][] = [];
    for (let i = 0; i <= 300; i++) {
      const x = model.domain[0] + ((model.domain[1] - model.domain[0]) * i) / 300;
      out.push([x, normPdf((x - mu) / sd) / sd]);
    }
    return out;
  }, [compareNormal, dist, model]);

  const yMax = Math.max(...model.pts.map((p) => p[1]), ...model.bars.map((b2) => b2.y), ...(normalOverlay?.map((p) => p[1]) ?? [0])) * 1.1;
  const show = (v: number, d = 3) => (Number.isFinite(v) ? fmt(v, d) : Number.isNaN(v) ? 'undefined' : '∞');

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Mean" value={show(model.moments.mean)} />
          <Stat label="Variance" value={show(model.moments.variance)} />
          <Stat label="Skewness" value={show(model.moments.skew, 2)} />
          <Stat label="Excess kurtosis" value={show(model.moments.kurt, 2)} sub="normal = 0" />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Distribution</div>
            <Segmented
              size="sm"
              value={dist}
              onChange={choose}
              options={[
                { value: 'normal', label: 'Normal' },
                { value: 'student', label: 'Student-t' },
                { value: 'lognormal', label: 'Lognormal' },
                { value: 'exponential', label: 'Exponential' },
                { value: 'uniform', label: 'Uniform' },
                { value: 'binomial', label: 'Binomial' },
                { value: 'poisson', label: 'Poisson' },
              ]}
            />
          </div>
          {cfg.p1 && <Slider label={cfg.p1.label} value={a} min={cfg.p1.min} max={cfg.p1.max} step={cfg.p1.step} onChange={setA} format={(v) => fmt(v, cfg.p1!.step < 1 ? 2 : 0)} />}
          <Slider label={cfg.p2.label} value={b} min={cfg.p2.min} max={cfg.p2.max} step={cfg.p2.step} onChange={setB} format={(v) => fmt(v, cfg.p2.step < 1 ? 2 : 0)} />
          {dist !== 'uniform' && <Toggle checked={compareNormal} onChange={setCompareNormal} label="Overlay matching normal" description="Same mean and variance" />}
        </>
      }
    >
      <ChartCard title={cfg.discrete ? 'Probability mass function' : 'Probability density function'}>
        <Plot
          height={props.compact ? 260 : 340}
          xDomain={model.domain}
          yDomain={[0, yMax || 1]}
          legend={normalOverlay ? [{ label: 'Selected distribution', color: C.violet }, { label: 'Normal, same mean & variance', color: C.orange, dashed: true }] : undefined}
        >
          {(s) => (
            <>
              {cfg.discrete ? (
                <Bars s={s} bars={model.bars} color={C.violet} gap={0} />
              ) : (
                <>
                  <Area s={s} points={model.pts} color={C.violet} opacity={0.12} base={0} />
                  <Line s={s} points={model.pts} color={C.violet} width={2.5} />
                </>
              )}
              {normalOverlay && <Line s={s} points={normalOverlay} color={C.orange} dashed />}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Excess kurtosis measures tail heaviness relative to the normal. Real-world quantities like request latencies, error sizes and gradient norms often have heavier tails than the normal, so a Student-t with a few degrees of freedom is frequently the better model.</Note>
    </LabFrame>
  );
}

