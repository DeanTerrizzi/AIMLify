import { useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Label, Line, Plot, VLine, niceTicks, type BarDatum, type Scales } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { SLOW_MS, anySlow, percentileSorted, shareAbove, simulateFanout, slowCallProb } from '@/lib/ml/latency';
import { leaderTrial, quorumTrial, summarise, type Trial } from '@/lib/ml/replication';
import { PARTITIONS, assign, buildRing, keyHash, movedShare, nodeLoads, partitionOwners, type Strategy } from '@/lib/ml/sharding';
import { OFFLINE_DELAY, OUTAGE, SPAN, eventTimeWindows, generateStream, processingTimeWindows, type StreamEvent } from '@/lib/ml/streams';
import { Random } from '@/lib/random';
import { btreeStats, readCost, simulateLsm, spaceAmplification, type Compaction, type LsmState } from '@/lib/ml/storage';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';

/* ------------------------------- Tail latency ------------------------------- */

const MAX_FANOUT = 200;
const LOG_LO = Math.log10(2);
const LOG_HI = Math.log10(3000);
const LOG_BIN = 0.05;
const LOG_TICKS = [3, 10, 30, 100, 300, 1000, 3000].map(Math.log10);

function ms(x: number): string {
  if (!Number.isFinite(x)) return '–';
  return x >= 100 ? `${Math.round(x)} ms` : `${fmt(x, 1)} ms`;
}

function logHistogram(sorted: Float64Array): BarDatum[] {
  const bins = Math.round((LOG_HI - LOG_LO) / LOG_BIN);
  const counts = new Array<number>(bins).fill(0);
  for (const x of sorted) {
    const b = Math.floor((Math.log10(Math.max(x, 1e-9)) - LOG_LO) / LOG_BIN);
    counts[Math.min(bins - 1, Math.max(0, b))]++;
  }
  return counts.map((c, i) => ({ x0: LOG_LO + i * LOG_BIN, x1: LOG_LO + (i + 1) * LOG_BIN, y: (100 * c) / sorted.length }));
}

export function TailLatencyLab(props: WidgetProps) {
  const [fanout, setFanout] = useState(() => num(props, 'fanout', 1));
  const [hiccup, setHiccup] = useState(() => num(props, 'hiccup', 1));
  const [hedge, setHedge] = useState(false);
  const [hedgeAfter, setHedgeAfter] = useState(20);
  const [seed, reroll] = useSeed(1);

  // More user requests when the fan-out is small, so the request statistics stay smooth.
  const requests = Math.min(20000, Math.max(3000, Math.round(240000 / fanout)));
  const sim = useMemo(() => simulateFanout(requests, fanout, hiccup / 100, hedge ? hedgeAfter : null, seed), [requests, fanout, hiccup, hedge, hedgeAfter, seed]);

  const slowShare = shareAbove(sim.requests, SLOW_MS);
  const pPlain = slowCallProb(SLOW_MS, hiccup / 100, null);
  const pCall = slowCallProb(SLOW_MS, hiccup / 100, hedge ? hedgeAfter : null);
  const theory = anySlow(pCall, fanout);
  const callBars = useMemo(() => logHistogram(sim.calls), [sim]);
  const requestBars = useMemo(() => logHistogram(sim.requests), [sim]);
  const yMax = Math.max(...callBars.map((b) => b.y), ...requestBars.map((b) => b.y)) * 1.15;
  const reqP50 = percentileSorted(sim.requests, 50);
  const reqP99 = percentileSorted(sim.requests, 99);

  const fanouts = Array.from({ length: MAX_FANOUT }, (_, i) => i + 1);
  const unhedgedCurve = fanouts.map((n) => [n, 100 * anySlow(pPlain, n)] as const);
  const hedgedCurve = fanouts.map((n) => [n, 100 * anySlow(pCall, n)] as const);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Slow calls" value={pct(pCall, pCall > 0 && pCall < 0.001 ? 3 : 1)} sub={`over ${SLOW_MS} ms`} />
          <Stat label="Slow requests" value={pct(slowShare, 1)} sub={`theory: ${pct(theory, 1)}`} tone={slowShare > 0.1 ? 'bad' : slowShare < 0.02 ? 'good' : undefined} />
          <Stat label="Request p99" value={ms(reqP99)} sub={`median ${ms(reqP50)}`} />
          <Stat label="Extra load" value={`+${pct(sim.backupShare, 1)}`} sub={hedge ? 'backup requests' : 'hedging is off'} />
        </>
      }
      controls={
        <>
          <Slider label="Fan-out" value={fanout} min={1} max={MAX_FANOUT} onChange={setFanout} format={(v) => `${v} ${v === 1 ? 'backend' : 'backends'}`} hint="How many backend calls each user request waits for." />
          <Slider label="Hiccup rate" value={hiccup} min={0} max={5} step={0.1} onChange={setHiccup} format={(v) => `${fmt(v, 1)}%`} hint="The share of calls that stall for a few hundred milliseconds." />
          <Toggle checked={hedge} onChange={setHedge} label="Hedged requests" description="If a call hasn't answered after a delay, send a backup to another replica and use whichever answers first." />
          {hedge && <Slider label="Send the backup after" value={hedgeAfter} min={5} max={100} step={5} onChange={setHedgeAfter} format={(v) => `${v} ms`} hint="How long to wait for the first replica before sending a backup request." />}
        </>
      }
      actions={<RerollButton onClick={reroll} label="New samples" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="How long things take">
          <Plot
            height={250}
            xDomain={[LOG_LO, LOG_HI]}
            yDomain={[0, yMax]}
            xTickValues={LOG_TICKS}
            xFormat={(v) => String(Math.round(10 ** v))}
            yFormat={(v) => `${fmt(v, 0)}%`}
            xLabel="latency (ms, log scale)"
            legend={[
              { label: 'one call', color: C.blue, kind: 'box' },
              { label: fanout === 1 ? 'user request (1 call)' : `user request (${fanout} calls)`, color: C.orange, kind: 'box' },
              { label: `${SLOW_MS} ms target`, color: C.red, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={callBars} color={C.blue} opacity={0.45} gap={0} radius={1} />
                <Bars s={s} bars={requestBars} color={C.orange} opacity={0.6} gap={0} radius={1} />
                <VLine s={s} x={Math.log10(SLOW_MS)} color={C.red} label="target" />
                {hedge && <VLine s={s} x={Math.log10(hedgeAfter)} color={C.green} label="backup" labelY={28} />}
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title={`Share of requests over ${SLOW_MS} ms, by fan-out`}>
          <Plot
            height={250}
            xDomain={[1, MAX_FANOUT]}
            yDomain={[0, 100]}
            yFormat={(v) => `${fmt(v, 0)}%`}
            xLabel="fan-out (backends per request)"
            legend={[
              { label: hedge ? 'without hedging' : 'theory: 1 − (1 − p)ᴺ', color: C.violet },
              ...(hedge ? [{ label: 'with hedging', color: C.green }] : []),
              { label: 'simulated', color: C.orange, kind: 'dot' as const },
            ]}
          >
            {(s) => (
              <>
                <Line s={s} points={unhedgedCurve} color={C.violet} />
                {hedge && <Line s={s} points={hedgedCurve} color={C.green} />}
                <VLine s={s} x={fanout} />
                <Dots s={s} points={[[fanout, 100 * slowShare]]} color={C.orange} r={5} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        A backend call usually takes about 10 ms, but a small share of calls hit a hiccup, such as a garbage-collection pause, a queue behind an expensive request or a background compaction, and take a few hundred. A user request sends one call to each of its backends in parallel and has to wait for the slowest, so it is slow if <em>any</em> of its calls is: with N backends and a slow-call rate p, that happens with probability 1 − (1 − p)<sup>N</sup>. A hedged request sends a backup to a second replica when the first hasn’t answered in time, and takes whichever answer comes first. The extra load is the share of calls that needed a backup.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Storage engines ----------------------------- */

const MAX_WRITES = 100000;
const MEMTABLE = 250;
const UPDATE_KEYS = 10000;

function short(n: number): string {
  return n >= 10000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${fmt(n / 1000, 1)}k` : String(n);
}

function LevelsView({ state, policy }: { state: LsmState; policy: Compaction }) {
  const W = 320;
  const labelW = 70;
  const rightW = 50;
  const barW = W - labelW - rightW;
  const rowH = 26;
  const rows = state.levels.length + 1;
  const H = rows * rowH + 8;
  const totals = state.levels.map((level) => level.reduce((s, r) => s + r.length, 0));
  const maxTotal = Math.max(1, ...totals);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label="The memtable and the sorted runs on each level of the LSM-tree">
      <g transform="translate(0, 4)">
        <text x={0} y={rowH / 2 + 4} fontSize={12} fontWeight={600} fill="var(--chart-text)">
          memtable
        </text>
        <rect x={labelW} y={4} width={barW * 0.3} height={rowH - 8} rx={4} fill="none" stroke={C.green} strokeDasharray="3 3" />
        <rect x={labelW} y={4} width={(barW * 0.3 * state.memtable) / MEMTABLE} height={rowH - 8} rx={4} fill={C.green} opacity={0.5} />
        <text x={W} y={rowH / 2 + 4} fontSize={11} textAnchor="end" fill="var(--chart-text)">
          {state.memtable}/{MEMTABLE}
        </text>
        {state.levels.map((level, i) => {
          const y = (i + 1) * rowH;
          const width = totals[i] ? barW * Math.sqrt(totals[i] / maxTotal) : 0;
          const gap = level.length > 1 ? 2 : 0;
          let x = labelW;
          return (
            <g key={i}>
              <text x={0} y={y + rowH / 2 + 4} fontSize={12} fontWeight={600} fill="var(--chart-text)">
                L{i}
                {i === 0 ? ' flushes' : ''}
              </text>
              <line x1={labelW} x2={labelW + barW} y1={y + rowH / 2} y2={y + rowH / 2} stroke="var(--am-line-strong)" strokeDasharray="2 4" />
              {level.map((run, j) => {
                const w = Math.max(2, (width * run.length) / totals[i] - gap);
                const rect = <rect key={j} x={x} y={y + 3} width={w} height={rowH - 6} rx={3} fill={policy === 'leveled' ? C.blue : C.violet} opacity={0.75 - Math.min(0.35, j * 0.05)} />;
                x += w + gap;
                return rect;
              })}
              <text x={W} y={y + rowH / 2 + 4} fontSize={11} textAnchor="end" fill="var(--chart-text)">
                {totals[i] ? `${short(totals[i])}${level.length > 1 ? ` · ${level.length}` : ''}` : 'empty'}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}

export function StorageEnginesLab(props: WidgetProps) {
  const [policy, setPolicy] = useState<Compaction>('leveled');
  const [workload, setWorkload] = useState<'new' | 'updates'>('new');
  const [ratio, setRatio] = useState(4);
  const [bloom, setBloom] = useState(10);
  const [recordBytes, setRecordBytes] = useState(128);
  const [writes, setWrites] = useState(MAX_WRITES);

  const keySpace = workload === 'new' ? 2 ** 30 : UPDATE_KEYS;
  const state = useMemo(() => simulateLsm({ keySpace, writes, memtable: MEMTABLE, ratio, policy, seed: 7 }), [keySpace, writes, ratio, policy]);
  const reads = useMemo(() => readCost(state, bloom), [state, bloom]);
  const btree = btreeStats(state.liveKeys, recordBytes);
  const writeAmp = writes ? state.diskWrites / writes : 0;
  const space = spaceAmplification(state);

  const lsmCurve = state.history.map(([u, d]) => [u / 1000, d / 1000] as const);
  const btreeCurve = [[0, 0], [writes / 1000, (writes * btree.writeAmp) / 1000]] as const;
  const once = [[0, 0], [writes / 1000, writes / 1000]] as const;
  const yMax = Math.max(1, (writes * Math.max(btree.writeAmp, writeAmp)) / 1000) * 1.08;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Write amplification" value={`${fmt(writeAmp, 1)}×`} sub={`B-tree: ${fmt(btree.writeAmp, 0)}×`} tone={writeAmp < btree.writeAmp ? 'good' : undefined} />
          <Stat label="Reads per lookup" value={fmt(reads.hit, 2)} sub={`missing key: ${fmt(reads.miss, 2)}`} tone={reads.hit > 1.5 ? 'bad' : undefined} />
          <Stat label="Space used" value={`${fmt(space, 2)}×`} sub={`B-tree: ${fmt(btree.spaceAmp, 2)}×`} tone={space > 2 ? 'bad' : undefined} />
          <Stat label="Sorted runs" value={reads.runs} sub={`in ${state.levels.length} ${state.levels.length === 1 ? 'level' : 'levels'}`} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Compaction</div>
            <Segmented value={policy} onChange={setPolicy} options={[{ value: 'leveled', label: 'Leveled' }, { value: 'tiered', label: 'Tiered' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Workload</div>
            <Segmented value={workload} onChange={setWorkload} options={[{ value: 'new', label: 'New keys' }, { value: 'updates', label: 'Updates' }]} />
          </div>
          <Slider label="Writes so far" value={writes} min={0} max={MAX_WRITES} step={MEMTABLE} onChange={setWrites} format={(v) => v.toLocaleString('en-GB')} hint="Scrub through time to watch flushes and compactions." />
          <Slider label={policy === 'leveled' ? 'Size ratio between levels' : 'Runs merged per tier'} value={ratio} min={2} max={10} onChange={setRatio} format={(v) => `${v}`} />
          <Slider label="Bloom filter" value={bloom} min={0} max={16} onChange={setBloom} format={(v) => (v === 0 ? 'off' : `${v} bits/key`)} hint="Bits of Bloom filter per key in each sorted run." />
          <Slider label="Record size" value={recordBytes} min={64} max={1024} step={64} onChange={setRecordBytes} format={(v) => `${v} B`} hint="Affects the B-tree, which rewrites a whole 4 KB page for each update." />
        </>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={`The LSM-tree after ${writes.toLocaleString('en-GB')} writes`}>
          <LevelsView state={state} policy={policy} />
          <div className="mt-2 text-xs text-muted">
            Each bar is a sorted run on disk, with widths on a square-root scale. On the right: records on the level{policy === 'tiered' ? ', and how many runs hold them' : ''}.
            {workload === 'updates' ? ' With updates, the same key can sit in several runs until compaction merges them.' : ''}
          </div>
        </ChartCard>
        <ChartCard title="Records written to disk">
          <Plot
            height={250}
            xDomain={[0, Math.max(1, writes / 1000)]}
            yDomain={[0, yMax]}
            xLabel="records written by the application (thousands)"
            yFormat={(v) => (v === 0 ? '0' : v >= 1000 ? `${fmt(v / 1000, v % 1000 === 0 ? 0 : 1)}M` : `${fmt(v, 0)}k`)}
            legend={[
              { label: 'LSM-tree', color: policy === 'leveled' ? C.blue : C.violet },
              { label: 'B-tree', color: C.orange },
              { label: 'each record once', color: C.muted, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <Line s={s} points={once} color={C.muted} dashed />
                <Line s={s} points={btreeCurve} color={C.orange} />
                <Line s={s} points={lsmCurve} color={policy === 'leveled' ? C.blue : C.violet} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Every write goes to a write-ahead log and an in-memory memtable. When the memtable holds {MEMTABLE} records, it is flushed to level 0 as a sorted run. <strong>Leveled</strong> compaction keeps one sorted run per level and merges a level into the next when it outgrows its capacity, which grows by the size ratio at each level. <strong>Tiered</strong> compaction lets runs pile up and merges a tier of them into one bigger run. A lookup checks the memtable, then each run from newest to oldest, and each check costs a disk read unless the run&apos;s Bloom filter rules the key out. The B-tree for comparison rewrites a whole 4 KB page and a log record for every random update, and reads one page per lookup. This simulator merges whole levels at once; real engines merge a file at a time, which spreads the work out but writes about as much in total.
      </Note>
    </LabFrame>
  );
}

/* -------------------------------- Replication ------------------------------- */

type ReplicationMode = 'leader' | 'quorum';
const GAPS = Array.from({ length: 21 }, (_, i) => i * 5);

function Timeline({ trial, labels }: { trial: Trial; labels: string[] }) {
  const W = 320;
  const labelW = 62;
  const padR = 12;
  const rowH = 26;
  const top = 18;
  const H = top + labels.length * rowH + 24;
  const finite = [...trial.apply, ...trial.readArrive, trial.readAt, trial.ack].filter(Number.isFinite);
  const tMax = Math.max(10, ...finite) * 1.12;
  const x = (t: number) => labelW + ((W - labelW - padR) * t) / tMax;
  const ticks = niceTicks(0, tMax, 4);
  const used = new Set(trial.used);
  const close = Number.isFinite(trial.ack) && Math.abs(x(trial.readAt) - x(trial.ack)) < 26;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label="Timeline of one write and one read across the replicas">
      {Number.isFinite(trial.ack) && (
        <g>
          <line x1={x(trial.ack)} x2={x(trial.ack)} y1={top - 6} y2={top + labels.length * rowH} stroke={C.green} strokeDasharray="4 3" />
          <text x={x(trial.ack) - (close ? 3 : 0)} y={top - 8} fontSize={10} textAnchor={close ? 'end' : 'middle'} fill={C.green}>
            ack
          </text>
        </g>
      )}
      <line x1={x(trial.readAt)} x2={x(trial.readAt)} y1={top - 6} y2={top + labels.length * rowH} stroke={C.orange} strokeDasharray="4 3" />
      <text x={x(trial.readAt) + (close ? 3 : 0)} y={top - 8} fontSize={10} textAnchor={close ? 'start' : 'middle'} fill={C.orange}>
        read
      </text>
      {labels.map((label, i) => {
        const y = top + i * rowH + rowH / 2;
        const applied = trial.apply[i];
        const down = !Number.isFinite(applied);
        const isUsed = used.has(i);
        const sawIt = isUsed && applied <= trial.readArrive[i];
        return (
          <g key={label}>
            <text x={0} y={y + 4} fontSize={11.5} fontWeight={isUsed ? 700 : 500} fill="var(--chart-text)">
              {label}
            </text>
            <line x1={labelW} x2={W - padR} y1={y} y2={y} stroke="var(--am-line-strong)" strokeDasharray={down ? '2 4' : undefined} />
            {down ? (
              <text x={labelW + 6} y={y - 5} fontSize={10} fill={C.red}>
                down
              </text>
            ) : (
              <>
                <line x1={labelW} x2={x(applied)} y1={y} y2={y} stroke={C.blue} strokeWidth={3} opacity={0.35} />
                <circle cx={x(applied)} cy={y} r={5} fill={C.blue} />
              </>
            )}
            {isUsed && Number.isFinite(trial.readArrive[i]) && (
              <path d={`M ${x(trial.readArrive[i])} ${y - 7} l 6 7 l -6 7 l -6 -7 z`} fill={sawIt ? C.green : C.red} stroke="var(--am-surface)" strokeWidth={1} />
            )}
          </g>
        );
      })}
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 6} fontSize={10} textAnchor="middle" fill="var(--chart-text)">
          {t} ms
        </text>
      ))}
    </svg>
  );
}

export function ReplicationLab(props: WidgetProps) {
  const [mode, setMode] = useState<ReplicationMode>('leader');
  const [followers, setFollowers] = useState(3);
  const [lag, setLag] = useState(20);
  const [syncFollower, setSyncFollower] = useState(false);
  const [ryw, setRyw] = useState(false);
  const [n, setN] = useState(3);
  const [wRaw, setW] = useState(1);
  const [rRaw, setR] = useState(1);
  const [downRaw, setDown] = useState(0);
  const [delay, setDelay] = useState(5);
  const [gap, setGap] = useState(0);
  const [seed, reroll] = useSeed(4);

  const w = Math.min(wRaw, n);
  const r = Math.min(rRaw, n);
  const down = Math.min(downRaw, n - 1);
  const makeTrial = useMemo(
    () => (g: number) =>
      mode === 'leader'
        ? (rng: Random) => leaderTrial({ followers, meanLag: lag, syncFollower, readYourWrites: ryw, gap: g }, rng)
        : (rng: Random) => quorumTrial({ n, w, r, down, meanDelay: delay, gap: g }, rng),
    [mode, followers, lag, syncFollower, ryw, n, w, r, down, delay],
  );
  const summary = useMemo(() => summarise(makeTrial(gap), 4000, seed), [makeTrial, gap, seed]);
  const curve = useMemo(() => GAPS.map((g) => [g, 100 * (summarise(makeTrial(g), 1500, seed + g).stale || 0)] as const), [makeTrial, seed]);
  const sample = useMemo(() => makeTrial(gap)(new Random(seed + 991)), [makeTrial, gap, seed]);
  const labels = mode === 'leader' ? ['leader', ...Array.from({ length: followers }, (_, i) => `follower ${i + 1}`)] : Array.from({ length: n }, (_, i) => `replica ${i + 1}`);

  const available = summary.available > 0;
  const staleText = available ? pct(summary.stale, 1) : '–';
  const yMax = Math.max(5, ...curve.map(([, y]) => y)) * 1.15;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        mode === 'leader' ? (
          <>
            <Stat label="Stale reads" value={staleText} sub={`read after ${gap} ms`} tone={summary.stale > 0.05 ? 'bad' : summary.stale === 0 ? 'good' : undefined} />
            <Stat label="Write latency" value={ms(summary.writeMedian)} sub={`p99 ${ms(summary.writeP99)}`} />
            <Stat label="Reads on leader" value={pct(ryw ? 1 : 1 / (followers + 1), 0)} sub="share of read load" />
            <Stat label="Copies at ack" value={syncFollower ? '2' : '1'} sub={syncFollower ? 'leader + 1 follower' : 'leader only'} tone={syncFollower ? 'good' : 'bad'} />
          </>
        ) : (
          <>
            <Stat label="Stale reads" value={staleText} sub={`read after ${gap} ms`} tone={!available ? 'bad' : summary.stale > 0.05 ? 'bad' : summary.stale === 0 ? 'good' : undefined} />
            <Stat label="Write latency" value={available ? ms(summary.writeMedian) : '–'} sub={available ? `p99 ${ms(summary.writeP99)}` : 'too few replicas'} />
            <Stat label="Read latency" value={available ? ms(summary.readMedian) : '–'} sub={`waits for ${r} of ${n}`} />
            <Stat label={available ? 'Survives' : 'Unavailable'} value={available ? `${Math.min(n - w, n - r)} down` : `${down} down`} sub={`w + r ${w + r > n ? '>' : '≤'} n`} tone={available ? (w + r > n ? 'good' : undefined) : 'bad'} />
          </>
        )
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Replication</div>
            <Segmented value={mode} onChange={setMode} options={[{ value: 'leader', label: 'Leader and followers' }, { value: 'quorum', label: 'Leaderless quorums' }]} />
          </div>
          {mode === 'leader' ? (
            <>
              <Slider label="Followers" value={followers} min={1} max={6} onChange={setFollowers} />
              <Slider label="Replication lag" value={lag} min={1} max={100} onChange={setLag} format={(v) => `${v} ms`} hint="Mean delay before a follower applies a write." />
              <Toggle checked={syncFollower} onChange={setSyncFollower} label="Synchronous follower" description="Acknowledge a write only once the first follower has it too." />
              <Toggle checked={ryw} onChange={setRyw} label="Read your own writes" description="Send this user’s reads to the leader." />
            </>
          ) : (
            <>
              <Slider label="Replicas (n)" value={n} min={1} max={7} onChange={setN} />
              <Slider label="Write quorum (w)" value={w} min={1} max={n} onChange={setW} format={(v) => `${v} of ${n}`} />
              <Slider label="Read quorum (r)" value={r} min={1} max={n} onChange={setR} format={(v) => `${v} of ${n}`} />
              <Slider label="Replicas down" value={down} min={0} max={n - 1} onChange={setDown} />
              <Slider label="Network delay" value={delay} min={1} max={50} onChange={setDelay} format={(v) => `${v} ms`} hint="Mean one-way delay to each replica." />
            </>
          )}
          <Slider label="Read after" value={gap} min={0} max={100} step={5} onChange={setGap} format={(v) => `${v} ms`} hint="Time between the write being acknowledged and the read." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New write" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="One write, then one read">
          <Timeline trial={sample} labels={labels} />
          <div className="mt-2 text-xs text-muted">
            Blue dots: when each replica applied the write. Diamonds: when the read reached the replica{mode === 'quorum' ? 's whose answers it used' : ' it asked'}, green if that replica already had the write.{' '}
            <span className="font-semibold text-ink-soft">{!sample.ok ? 'Too few replicas are up: the request fails.' : sample.fresh ? 'This read saw the new value.' : 'This read returned the old value.'}</span>
          </div>
        </ChartCard>
        <ChartCard title="Chance of a stale read">
          <Plot height={250} xDomain={[0, 100]} yDomain={[0, yMax]} xLabel="time from the write’s acknowledgement to the read (ms)" yFormat={(v) => `${fmt(v, 0)}%`}>
            {(s) =>
              available ? (
                <>
                  <Line s={s} points={curve} color={C.violet} />
                  <VLine s={s} x={gap} />
                  <Dots s={s} points={[[gap, 100 * summary.stale]]} color={C.orange} r={5} />
                </>
              ) : (
                <Label s={s} x={50} y={yMax / 2} anchor="middle">
                  Unavailable: fewer than {down >= n - w + 1 ? `w = ${w}` : `r = ${r}`} replicas are up
                </Label>
              )
            }
          </Plot>
        </ChartCard>
      </div>
      <Note>
        {mode === 'leader'
          ? 'Every write goes to the leader, which acknowledges it at once (or, with a synchronous follower, once that follower has it too) and streams it to the followers, each of which applies it after a random replication lag. A read goes to a random replica, so a user who reads straight after writing often lands on a follower that hasn’t caught up yet. Reading your own writes from the leader fixes that for the writer, at the cost of more load on the leader.'
          : 'There is no leader. The client sends each write to every replica and calls it done when w of them have confirmed it, and sends each read to every replica and uses the first r answers, keeping the newest version among them. When w + r > n, the replicas that confirmed the write and the replicas that answered the read must overlap, so the read can’t miss the write. With smaller quorums, reads are usually, but not always, fresh, and they get fresher the longer you wait.'}
      </Note>
    </LabFrame>
  );
}

/* --------------------------------- Sharding --------------------------------- */

const SHARD_KEYS = 3000;
const SHOWN_KEYS = 320;
const HOT_SHARE = 0.3;
const TWO32 = 2 ** 32;

function nodeColor(i: number): string {
  return `hsl(${(i * 137.508) % 360} 68% 58%)`;
}

function polar(cx: number, cy: number, r: number, frac: number): [number, number] {
  const a = frac * 2 * Math.PI;
  return [cx + r * Math.sin(a), cy - r * Math.cos(a)];
}

function arcPath(cx: number, cy: number, r: number, from: number, to: number): string {
  const span = to - from;
  if (span >= 0.9999) return `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r}`;
  const [x0, y0] = polar(cx, cy, r, from);
  const [x1, y1] = polar(cx, cy, r, to);
  return `M ${x0} ${y0} A ${r} ${r} 0 ${span > 0.5 ? 1 : 0} 1 ${x1} ${y1}`;
}

/** Arcs [from, to) of the ring (as fractions of a turn) and their owners, merging neighbours with the same owner. */
function ringArcs(strategy: Strategy, nodes: number, vnodes: number): { from: number; to: number; owner: number }[] {
  const raw: { from: number; to: number; owner: number }[] = [];
  if (strategy === 'partitions') {
    const owner = partitionOwners(nodes);
    for (let p = 0; p < PARTITIONS; p++) raw.push({ from: p / PARTITIONS, to: (p + 1) / PARTITIONS, owner: owner[p] });
  } else if (strategy === 'ring') {
    const ring = buildRing(nodes, vnodes);
    const pts = Array.from(ring.points, (h) => h / TWO32);
    for (let i = 0; i < pts.length; i++) {
      const prev = i === 0 ? pts[pts.length - 1] - 1 : pts[i - 1];
      raw.push({ from: prev, to: pts[i], owner: ring.owners[i] });
    }
  }
  const merged: typeof raw = [];
  for (const a of raw) {
    const last = merged[merged.length - 1];
    if (last && last.owner === a.owner && Math.abs(last.to - a.from) < 1e-12) last.to = a.to;
    else merged.push({ ...a });
  }
  return merged;
}

function RingView({ strategy, nodes, vnodes, owners, moved }: { strategy: Strategy; nodes: number; vnodes: number; owners: Int32Array; moved: Int32Array | null }) {
  const size = 300;
  const cx = size / 2;
  const cy = size / 2;
  const arcs = useMemo(() => ringArcs(strategy, nodes, vnodes), [strategy, nodes, vnodes]);
  const ring = useMemo(() => (strategy === 'ring' ? buildRing(nodes, vnodes) : null), [strategy, nodes, vnodes]);
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="mx-auto block h-auto w-full max-w-[340px]" role="img" aria-label="The hash space drawn as a ring, with keys coloured by the node that stores them">
      <circle cx={cx} cy={cy} r={118} fill="none" stroke="var(--am-line-strong)" strokeWidth={14} />
      {arcs.map((a, i) => (
        <path key={i} d={arcPath(cx, cy, 118, a.from, a.to)} fill="none" stroke={nodeColor(a.owner)} strokeWidth={14} opacity={0.85} />
      ))}
      {ring &&
        Array.from(ring.points).map((h, i) => {
          const [x0, y0] = polar(cx, cy, 127, h / TWO32);
          const [x1, y1] = polar(cx, cy, 136, h / TWO32);
          return <line key={i} x1={x0} y1={y0} x2={x1} y2={y1} stroke={nodeColor(ring.owners[i])} strokeWidth={vnodes > 30 ? 1 : 2} />;
        })}
      {Array.from({ length: SHOWN_KEYS }, (_, k) => {
        const h = keyHash(k);
        const r = 76 + ((h >>> 7) % 26);
        const [x, y] = polar(cx, cy, r, h / TWO32);
        const wasMoved = moved !== null && moved[k] !== owners[k];
        return <circle key={k} cx={x} cy={y} r={wasMoved ? 3.6 : 2.6} fill={nodeColor(owners[k])} stroke={wasMoved ? 'var(--am-ink)' : 'none'} strokeWidth={1.2} />;
      })}
      <text x={cx} y={cy - 6} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--chart-text)">
        {strategy === 'mod' ? 'hash mod N' : strategy === 'partitions' ? `${PARTITIONS} partitions` : `${nodes * vnodes} points`}
      </text>
      <text x={cx} y={cy + 12} textAnchor="middle" fontSize={11} fill="var(--chart-text)">
        {nodes} {nodes === 1 ? 'node' : 'nodes'}
      </text>
    </svg>
  );
}

export function ShardingLab(props: WidgetProps) {
  const [strategy, setStrategy] = useState<Strategy>('mod');
  const [nodes, setNodes] = useState(10);
  const [vnodes, setVnodes] = useState(1);
  const [hot, setHot] = useState(false);
  const [salt, setSalt] = useState(1);

  const owners = useMemo(() => assign(strategy, SHARD_KEYS, nodes, vnodes), [strategy, nodes, vnodes]);
  const before = useMemo(() => (nodes > 1 ? assign(strategy, SHARD_KEYS, nodes - 1, vnodes) : null), [strategy, nodes, vnodes]);
  const moved = before ? movedShare(before, owners) : NaN;
  const loads = useMemo(() => nodeLoads(strategy, SHARD_KEYS, nodes, vnodes, hot ? HOT_SHARE : 0, hot ? salt : 1), [strategy, nodes, vnodes, hot, salt]);
  const mean = 1 / nodes;
  const busiest = Math.max(...loads) / mean;
  const quietest = Math.min(...loads) / mean;
  const bars: BarDatum[] = loads.map((l, i) => ({ x0: i + 0.5, x1: i + 1.5, y: 100 * l }));
  const yMax = Math.max(...bars.map((b) => b.y)) * 1.15;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Keys moved" value={before ? pct(moved, 1) : '–'} sub={before ? `ideal: ${pct(1 / nodes, 1)}` : 'add a second node'} tone={before ? (moved > 2 / nodes ? 'bad' : 'good') : undefined} />
          <Stat label="Busiest node" value={`${fmt(busiest, 2)}×`} sub="the average load" tone={busiest > 1.5 ? 'bad' : busiest < 1.2 ? 'good' : undefined} />
          <Stat label="Quietest node" value={`${fmt(quietest, 2)}×`} sub="the average load" />
          <Stat
            label={strategy === 'ring' ? 'Ring points' : strategy === 'partitions' ? 'Partitions' : 'Buckets'}
            value={strategy === 'ring' ? nodes * vnodes : strategy === 'partitions' ? PARTITIONS : nodes}
            sub={strategy === 'ring' ? `${vnodes} per node` : strategy === 'partitions' ? `about ${Math.round(PARTITIONS / nodes)} per node` : 'one per node'}
          />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Strategy</div>
            <Segmented
              value={strategy}
              onChange={setStrategy}
              options={[
                { value: 'mod', label: 'hash mod N' },
                { value: 'partitions', label: 'Fixed partitions' },
                { value: 'ring', label: 'Consistent hashing' },
              ]}
            />
          </div>
          <Slider label="Nodes" value={nodes} min={1} max={20} onChange={setNodes} hint="Keys moved compares this many nodes with one fewer." />
          {strategy === 'ring' && <Slider label="Virtual nodes per node" value={vnodes} min={1} max={128} onChange={setVnodes} hint="Points each node owns on the ring." />}
          <Toggle checked={hot} onChange={setHot} label="A hot key" description={`One key receives ${pct(HOT_SHARE, 0)} of all requests, like a celebrity’s profile.`} />
          {hot && <Slider label="Salt the hot key" value={salt} min={1} max={20} onChange={setSalt} format={(v) => (v === 1 ? 'off' : `${v} sub-keys`)} hint="Split the hot key into sub-keys that land on different nodes." />}
        </>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Where the keys live">
          <RingView strategy={strategy} nodes={nodes} vnodes={vnodes} owners={owners} moved={before} />
          <div className="mt-2 text-xs text-muted">
            Each dot is a key, placed by its hash and coloured by the node that stores it. Outlined dots moved when node {nodes} joined.
            {strategy === 'mod' ? ' With hash mod N, a key’s position on the ring says nothing about its node.' : strategy === 'partitions' ? ' The coloured band shows which node owns each partition.' : ' The coloured band shows which node owns each arc; the ticks are its points.'}
          </div>
        </ChartCard>
        <ChartCard title="Share of requests per node">
          <Plot height={250} xDomain={[0.5, nodes + 0.5]} yDomain={[0, yMax]} xLabel="node" xTickValues={Array.from({ length: nodes }, (_, i) => i + 1).filter((i) => nodes <= 10 || i % 2 === 1)} xFormat={(v) => String(Math.round(v))} yFormat={(v) => `${fmt(v, v < 10 ? 1 : 0)}%`}>
            {(s) => (
              <>
                <Bars s={s} bars={bars} color={(_, i) => nodeColor(i)} opacity={0.85} gap={nodes > 12 ? 1 : 3} radius={3} />
                <HLine s={s} y={100 * mean} label="average" />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        There are {SHARD_KEYS.toLocaleString('en-GB')} keys, each sent to a node by its 32-bit hash. <strong>Hash mod N</strong> takes the remainder after dividing by the number of nodes, so changing the number of nodes changes almost every remainder. <strong>Fixed partitions</strong> split the hash space into {PARTITIONS} partitions; a new node takes a fair share of whole partitions from the others, and only those keys move. <strong>Consistent hashing</strong> gives each node points on a ring, and each key belongs to the first point clockwise from its hash: a new node takes over only the arcs just before its points. With one point per node, the arcs are wildly uneven; many virtual nodes per node even them out. No hashing scheme can split a single hot key, but salting it into sub-keys can.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Stream windows ------------------------------ */

const WINDOW_SIZES = [5, 10, 20, 30];
const Y_TOP = SPAN + 30;
const TEN_S = [0, 10, 20, 30, 40, 50, 60];
const LAGS = Array.from({ length: 41 }, (_, i) => i / 2);
const DELAYS = Array.from({ length: 16 }, (_, i) => (i + 1) / 2);

type Windowing = 'event' | 'processing';
type LatePolicy = 'drop' | 'correct';

function secs(x: number): string {
  return Number.isFinite(x) ? `${fmt(x, 1)} s` : '–';
}

function EventMarks({ s, events, flags }: { s: Scales; events: StreamEvent[]; flags: Uint8Array }) {
  const top = s.y(Y_TOP);
  const mark = (e: StreamEvent, i: number, flagged: boolean) => {
    if (e.t >= SPAN || Boolean(flags[i]) !== flagged) return null;
    const color = flagged ? C.red : C.blue;
    const x = s.x(e.t);
    // Events that arrive after the top of the chart are drawn as small triangles along the top edge.
    return e.arrive > Y_TOP ? <path key={i} d={`M${x},${top + 1} l3.5,6 l-7,0 z`} fill={color} /> : <circle key={i} cx={x} cy={s.y(e.arrive)} r={2.6} fill={color} opacity={flagged ? 1 : 0.7} />;
  };
  // Flagged events go on top, so they aren't hidden behind the crowd.
  return (
    <g>
      {events.map((e, i) => mark(e, i, false))}
      {events.map((e, i) => mark(e, i, true))}
    </g>
  );
}

export function StreamWindowsLab(props: WidgetProps) {
  const [windowing, setWindowing] = useState<Windowing>('event');
  const [size, setSize] = useState(10);
  const [lag, setLag] = useState(() => num(props, 'lag', 3));
  const [policy, setPolicy] = useState<LatePolicy>('drop');
  const [delay, setDelay] = useState(() => num(props, 'delay', 1.5));
  const [offline, setOffline] = useState(2);
  const [outage, setOutage] = useState(false);
  const [seed, reroll] = useSeed(5);

  const events = useMemo(() => generateStream({ meanDelay: delay, offline: offline / 100, outage, seed }), [delay, offline, outage, seed]);
  const ev = useMemo(() => eventTimeWindows(events, size, lag), [events, size, lag]);
  const proc = useMemo(() => processingTimeWindows(events, size), [events, size]);
  const byEvent = windowing === 'event';
  const curve = useMemo(
    () =>
      byEvent
        ? LAGS.map((l) => [l, 100 * eventTimeWindows(events, size, l).lateShare] as const)
        : DELAYS.map((d) => [d, 100 * processingTimeWindows(generateStream({ meanDelay: d, offline: offline / 100, outage, seed }), size).wrongShare] as const),
    [byEvent, events, size, offline, outage, seed],
  );
  const watermark = useMemo(() => {
    const out: [number, number][] = [];
    for (const p of ev.watermark) {
      out.push(p);
      if (p[1] > Y_TOP) break;
    }
    return out;
  }, [ev]);

  const count = SPAN / size;
  const boundaries = Array.from({ length: count - 1 }, (_, k) => (k + 1) * size);
  const worstDelay = Math.max(...ev.windows.map((w) => w.emitAt - w.end));
  const worstShortfall = Math.max(...ev.windows.map((w) => (w.truth ? (w.truth - w.first) / w.truth : 0)));
  const lastUpdate = Math.max(0, ...ev.windows.map((w) => w.lastArrival - w.emitAt));
  const countMax = Math.max(1, ...(byEvent ? ev.windows.map((w) => w.truth) : [...proc.counts, ...proc.truth])) * 1.15;
  const curveMax = Math.max(5, ...curve.map(([, y]) => y)) * 1.15;
  const truthStep = proc.truth.flatMap((t, k) => [[k * size, t] as const, [(k + 1) * size, t] as const]);
  const current = byEvent ? lag : delay;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        byEvent ? (
          <>
            <Stat label="Late events" value={pct(ev.lateShare, 1)} sub={`${ev.lateCount} of ${ev.total}`} tone={ev.lateShare > 0.05 ? 'bad' : ev.lateCount === 0 ? 'good' : undefined} />
            <Stat label="Result delay" value={secs(ev.medianDelay)} sub={`worst ${secs(worstDelay)}`} />
            {policy === 'drop' ? (
              <>
                <Stat label="Events lost" value={ev.lateCount} sub="dropped as late" tone={ev.lateCount ? 'bad' : 'good'} />
                <Stat label="Worst window" value={worstShortfall > 0 ? `−${pct(worstShortfall, 0)}` : 'exact'} sub="final count" tone={worstShortfall > 0.05 ? 'bad' : worstShortfall === 0 ? 'good' : undefined} />
              </>
            ) : (
              <>
                <Stat label="Corrections" value={ev.lateCount} sub="updated results" />
                <Stat label="Last update" value={secs(lastUpdate)} sub="after first result" tone={lastUpdate > 20 ? 'bad' : undefined} />
              </>
            )}
          </>
        ) : (
          <>
            <Stat label="Wrong window" value={pct(proc.wrongShare, 1)} sub="events misplaced" tone={proc.wrongShare > 0.05 ? 'bad' : undefined} />
            <Stat label="Result delay" value="0 s" sub="sent on the clock" tone="good" />
            <Stat label="Count error" value={pct(proc.countError, 1)} sub="over all windows" tone={proc.countError > 0.05 ? 'bad' : undefined} />
            <Stat label="Worst window" value={`±${pct(proc.worstError, 0)}`} sub="final count" tone={proc.worstError > 0.2 ? 'bad' : undefined} />
          </>
        )
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Windows by</div>
            <Segmented value={windowing} onChange={setWindowing} options={[{ value: 'event', label: 'Event time' }, { value: 'processing', label: 'Processing time' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Window size</div>
            <Segmented value={size} onChange={setSize} options={WINDOW_SIZES.map((v) => ({ value: v, label: `${v} s` }))} />
          </div>
          {byEvent && (
            <>
              <Slider label="Watermark lag" value={lag} min={0} max={20} step={0.5} onChange={setLag} format={(v) => `${fmt(v, 1)} s`} hint="How far the watermark trails the newest event time seen so far." />
              <div>
                <div className="mb-1.5 text-sm font-semibold text-ink-soft">Late events</div>
                <Segmented value={policy} onChange={setPolicy} options={[{ value: 'drop', label: 'Drop them' }, { value: 'correct', label: 'Send corrections' }]} />
              </div>
            </>
          )}
          <Slider label="Network delay" value={delay} min={0.5} max={8} step={0.5} onChange={setDelay} format={(v) => `${fmt(v, 1)} s`} hint="Mean delay between an event happening and the processor receiving it." />
          <Slider label="Offline devices" value={offline} min={0} max={20} onChange={setOffline} format={(v) => `${v}%`} hint={`Share of events from devices that were offline, which arrive ${OFFLINE_DELAY[0]} to ${OFFLINE_DELAY[1]} s late.`} />
          <Toggle checked={outage} onChange={setOutage} label="Network outage" description={`Nothing gets through from ${OUTAGE[0]} s to ${OUTAGE[1]} s; then the backlog rushes in.`} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New stream" />}
    >
      <ChartCard title="When each event happened, and when it arrived">
        <Plot
          height={props.compact ? 280 : 330}
          xDomain={[0, SPAN]}
          yDomain={[0, Y_TOP]}
          xLabel="event time: when it happened (s)"
          yLabel="processing time (s)"
          xTickValues={TEN_S}
          legend={
            byEvent
              ? [
                  { label: 'on time', color: C.blue, kind: 'dot' },
                  { label: 'late', color: C.red, kind: 'dot' },
                  { label: 'watermark', color: C.orange },
                  { label: 'result sent', color: C.green },
                  { label: 'no delay', color: C.muted, dashed: true },
                ]
              : [
                  { label: 'right window', color: C.blue, kind: 'dot' },
                  { label: 'wrong window', color: C.red, kind: 'dot' },
                  { label: 'window closes', color: C.green },
                  { label: 'no delay', color: C.muted, dashed: true },
                ]
          }
        >
          {(s) => (
            <>
              {outage && <rect x={s.x(0)} y={s.y(OUTAGE[1])} width={s.x(SPAN) - s.x(0)} height={s.y(OUTAGE[0]) - s.y(OUTAGE[1])} fill="var(--am-line-strong)" opacity={0.45} />}
              {outage && (
                <Label s={s} x={SPAN - 1} y={(OUTAGE[0] + OUTAGE[1]) / 2} anchor="end" dy={4}>
                  outage
                </Label>
              )}
              {!byEvent &&
                Array.from({ length: count }, (_, k) => (
                  <rect key={k} x={s.x(k * size)} y={s.y((k + 1) * size)} width={s.x((k + 1) * size) - s.x(k * size)} height={s.y(k * size) - s.y((k + 1) * size)} fill={C.green} opacity={0.12} />
                ))}
              {boundaries.map((b) => (
                <VLine key={b} s={s} x={b} color="var(--am-line-strong)" dashed={false} width={1} />
              ))}
              {!byEvent && Array.from({ length: count }, (_, k) => <HLine key={k} s={s} y={(k + 1) * size} color={C.green} dashed={false} width={1.5} />)}
              <Line s={s} points={[[0, 0], [SPAN, SPAN]]} color={C.muted} dashed width={1.5} />
              {byEvent && <Line s={s} points={watermark} color={C.orange} width={2} />}
              <EventMarks s={s} events={events} flags={byEvent ? ev.late : proc.wrong} />
              {byEvent &&
                ev.windows.map((w) => (
                  <line key={w.start} x1={s.x(w.start)} x2={s.x(w.end)} y1={s.y(w.emitAt)} y2={s.y(w.emitAt)} stroke={C.green} strokeWidth={3} strokeLinecap="round" />
                ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={byEvent ? 'Count per window' : 'Count per window, against the truth'}>
          <Plot
            height={230}
            xDomain={[0, SPAN]}
            yDomain={[0, countMax]}
            xLabel="window (s)"
            xTickValues={TEN_S}
            legend={
              byEvent
                ? [
                    { label: 'first result', color: C.blue, kind: 'box' },
                    policy === 'drop' ? { label: 'dropped as late', color: C.red, kind: 'box' } : { label: 'added by corrections', color: C.yellow, kind: 'box' },
                  ]
                : [
                    { label: 'counted', color: C.blue, kind: 'box' },
                    { label: 'really happened', color: C.ink },
                  ]
            }
          >
            {(s) =>
              byEvent ? (
                ev.windows.map((w) => (
                  <g key={w.start}>
                    <Bars s={s} bars={[{ x0: w.start, x1: w.end, y: w.first }]} color={C.blue} radius={w.truth > w.first ? 0 : 4} />
                    {w.truth > w.first && <Bars s={s} bars={[{ x0: w.start, x1: w.end, y: w.truth }]} base={w.first} color={policy === 'drop' ? C.red : C.yellow} />}
                  </g>
                ))
              ) : (
                <>
                  <Bars s={s} bars={proc.counts.map((c, k) => ({ x0: k * size, x1: (k + 1) * size, y: c }))} color={C.blue} />
                  <Line s={s} points={truthStep} color={C.ink} width={2} />
                </>
              )
            }
          </Plot>
        </ChartCard>
        <ChartCard title={byEvent ? 'Late events against the watermark lag' : 'Misplaced events against network delay'}>
          <Plot height={230} xDomain={byEvent ? [0, 20] : [0.5, 8]} yDomain={[0, curveMax]} xLabel={byEvent ? 'watermark lag (s)' : 'mean network delay (s)'} yFormat={(v) => `${fmt(v, 0)}%`}>
            {(s) => (
              <>
                <Line s={s} points={curve} color={C.red} />
                <VLine s={s} x={current} />
                <Dots s={s} points={[[current, 100 * (byEvent ? ev.lateShare : proc.wrongShare)]]} color={C.orange} r={5} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        {byEvent
          ? 'Each dot is an event: across, when it happened; up, when it reached the stream processor. Every event arrives after it happens, so the dots sit above the dashed line. The processor counts events in fixed windows of event time, but it can never be sure that no more events for a window are on their way. It guesses with a watermark: the newest event time seen so far, minus the lag. When the watermark passes the end of a window, the window sends its result (a green bar). Events for that window that arrive above its green bar are late, and are either dropped or sent as corrections. A longer lag makes fewer events late, but every result waits that much longer, and events from offline devices arrive so late that no sensible lag catches them all.'
          : 'Processing-time windows ignore when events happened and count whatever arrives during each window, so every result goes out the moment its window ends. An event is counted in the right window only if it lands in the shaded square on the diagonal. In a steady stream, events that slip into the next window are partly balanced by events slipping in from the previous one, so the counts look roughly right. Slow the network or cut it off, and the counts describe the network rather than the world.'}
      </Note>
    </LabFrame>
  );
}
