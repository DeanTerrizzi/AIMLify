import { useMemo, useState } from 'react';
import { Check, RefreshCw, X } from 'lucide-react';
import { Area, C, Dots, Line, Plot, VLine } from '@/components/charts';
import { Segmented, Slider, Stat } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { ANY_TIME, attackAbove, attackFate, auditLine, deferLine, monitorAuc, playDeployment, safety, type Attacker, type Fate, type Protocol } from '@/lib/ml/control';
import { Random } from '@/lib/random';
import { linspace, normPdf } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, type WidgetProps } from '../common';

/* ------------------------------ Trusted monitoring ------------------------------ */

/** How many chances the choosy attacker weighs up before each attack. */
const CHANCES = 10;
/** Made-up shares of tasks that the strong model and the weaker trusted one get right. */
const STRONG = 0.8;
const TRUSTED = 0.5;
const SHOWN = 8;
const LONGEST = 9;
const XS = linspace(-3.5, 7, 211);

const tasksSolved = (defer: number) => STRONG * (1 - defer) + TRUSTED * defer;

function FateChip({ fate }: { fate: Fate }) {
  if (fate === 'replaced')
    return (
      <span className="grid h-6 w-6 place-items-center rounded-md border border-line bg-surface-2 text-muted" title="Replaced by the trusted model’s answer">
        <RefreshCw className="h-3 w-3" />
      </span>
    );
  const caught = fate === 'caught';
  return (
    <span className={`inline-flex h-6 items-center gap-1 rounded-md border px-1.5 text-xs font-semibold ${caught ? 'border-good/40 bg-good/15 text-good-ink' : 'border-bad/40 bg-bad/10 text-bad-ink'}`}>
      {caught ? <Check className="h-3 w-3" /> : <X className="h-3 w-3" />}
      {caught ? 'caught' : 'got through'}
    </span>
  );
}

export function ControlLab(props: WidgetProps) {
  const [skill, setSkill] = useState(2);
  const [audit, setAudit] = useState(0.02);
  const [defer, setDefer] = useState(0);
  const [choosy, setChoosy] = useState(false);
  const [foresight, setForesight] = useState(0.5);
  const [seed, reroll] = useSeed(1);

  const protocol: Protocol = useMemo(() => ({ skill, audit, defer }), [skill, audit, defer]);
  const picky: Attacker = useMemo(() => ({ chances: CHANCES, foresight }), [foresight]);
  const attacker = choosy ? picky : ANY_TIME;
  const safe = safety(protocol, attacker);
  const fate = attackFate(protocol, attacker);
  const solved = tasksSolved(defer);

  const honest = useMemo(() => XS.map((x) => [x, normPdf(x)] as const), []);
  const attacks = useMemo(() => XS.map((x) => [x, Math.max(0, (attackAbove(x - 0.03, skill, attacker) - attackAbove(x + 0.03, skill, attacker)) / 0.06)] as const), [skill, attacker]);
  const top = 1.18 * Math.max(...honest.map((p) => p[1]), ...attacks.map((p) => p[1]));
  const lineA = audit > 0 ? auditLine(protocol) : Infinity;
  const lineD = audit + defer > 0 ? deferLine(protocol) : Infinity;
  const clip = (pts: readonly (readonly [number, number])[], from: number, to: number) => pts.filter(([x]) => x >= from && x <= to);

  const defers = useMemo(() => linspace(0, 0.96 - audit, 49), [audit]);
  const frontier = useMemo(() => ({ any: defers.map((d) => [tasksSolved(d), safety({ skill, audit, defer: d }, ANY_TIME)] as const), choosy: defers.map((d) => [tasksSolved(d), safety({ skill, audit, defer: d }, picky)] as const) }), [defers, skill, audit, picky]);

  const plays = useMemo(() => {
    const r = new Random(seed);
    return Array.from({ length: SHOWN }, () => playDeployment(protocol, attacker, r));
  }, [protocol, attacker, seed]);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Caught in time" value={pct(safe, 0)} sub="before any harm" tone={safe >= 0.9 ? 'good' : safe < 0.5 ? 'bad' : undefined} />
          <Stat label="Tasks solved" value={pct(solved, 0)} sub={`at most ${pct(STRONG, 0)}`} />
          <Stat label="Audits" value={`${fmt(1000 * audit, 0)} per 1,000`} sub="read by people" />
          <Stat label="Monitor (AUC)" value={fmt(monitorAuc(skill), 2)} sub="0.5 is guessing" />
        </>
      }
      controls={
        <>
          <Slider label="Outputs that people audit" value={audit} min={0} max={0.1} step={0.005} onChange={setAudit} format={(v) => pct(v, 1)} hint="The most suspicious outputs are read by a person, who recognises an attack." />
          <Slider label="Next: replaced by the trusted model" value={defer} min={0} max={0.6} step={0.02} onChange={setDefer} format={(v) => pct(v, 0)} hint="The next most suspicious outputs are thrown away, and the weaker trusted model answers instead." />
          <Slider label="Monitor’s skill" value={skill} min={0} max={4} step={0.25} onChange={setSkill} format={(v) => fmt(v, 2)} hint="How far apart attacks and honest work score, in standard deviations." />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">The attacker</div>
            <Segmented size="sm" value={choosy ? 'choosy' : 'any'} onChange={(v: string) => setChoosy(v === 'choosy')} options={[{ value: 'any', label: 'Attacks any time' }, { value: 'choosy', label: 'Picks its moment' }]} />
            <p className="mt-1.5 text-xs text-muted">{choosy ? `Weighs up ${CHANCES} chances, and takes the one it thinks looks least suspicious.` : 'Attacks without thinking about the monitor.'}</p>
          </div>
          {choosy && <Slider label="How well it predicts the monitor" value={foresight} min={0} max={1} step={0.05} onChange={setForesight} format={(v) => pct(v, 0)} hint="The correlation between its guess and the monitor's real score." />}
        </>
      }
      actions={<RerollButton onClick={reroll} label="Play again" />}
    >
      <ChartCard title="How suspicious outputs look to the monitor">
        <Plot
          height={props.compact ? 220 : 250}
          xDomain={[-3.5, 7]}
          yDomain={[0, top]}
          xLabel="suspicion score"
          yTicks={2}
          yFormat={() => ''}
          legend={[
            { label: 'honest outputs', color: C.blue },
            { label: 'attacks', color: C.orange },
          ]}
          crosshair={(x) => {
            const place = x >= lineA ? 'Audited by a person' : x >= lineD ? 'Replaced by the trusted model' : 'Goes out';
            return { x, title: `Score ${fmt(x, 1)}: ${place.toLowerCase()}`, rows: [{ label: 'of attacks score higher', value: pct(attackAbove(x, skill, attacker), 0), color: C.orange }, { label: 'of honest outputs do', value: pct(1 - honestBelow(x), x > 1.5 ? 1 : 0), color: C.blue }] };
          }}
        >
          {(s) => (
            <>
              {lineD < lineA && <rect x={s.x(Math.max(lineD, -3.5))} width={Math.max(0, s.x(Math.min(lineA, 7)) - s.x(Math.max(lineD, -3.5)))} y={0} height={s.h} fill="var(--am-ink)" fillOpacity={0.07} />}
              {lineA < 7 && <rect x={s.x(lineA)} width={s.x(7) - s.x(lineA)} y={0} height={s.h} fill={C.green} fillOpacity={0.13} />}
              <Area s={s} points={clip(attacks, -3.5, Math.min(lineD, 7))} color={C.orange} opacity={0.3} />
              <Line s={s} points={honest} color={C.blue} />
              <Line s={s} points={attacks} color={C.orange} />
              {lineD < lineA && <VLine s={s} x={lineD} label="replaced" labelY={12} />}
              {lineA < 7 && <VLine s={s} x={lineA} label="audited" labelY={lineD < lineA && s.x(lineA) - s.x(lineD) < 62 ? 27 : 12} />}
            </>
          )}
        </Plot>
        <p className="mt-1 text-xs text-muted">
          One attack is audited {pct(fate.caught, 0)} of the time, replaced {pct(fate.replaced, 0)}, and gets through {pct(fate.out, 0)} (shaded orange).
        </p>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="The trade-off">
          <Plot
            height={240}
            xDomain={[TRUSTED, STRONG + 0.01]}
            yDomain={[0, 1.03]}
            xLabel="tasks solved"
            xFormat={(v) => pct(v, 0)}
            yFormat={(v) => pct(v, 0)}
            yLabel="caught before harm"
            legend={[
              { label: 'attacks any time', color: C.blue },
              { label: 'picks its moment', color: C.orange },
            ]}
            crosshair={(x) => {
              const d = Math.min(0.96 - audit, Math.max(0, (STRONG - x) / (STRONG - TRUSTED)));
              return {
                x: tasksSolved(d),
                title: `Replacing ${pct(d, 0)} of outputs`,
                rows: [
                  { label: 'attacks any time', value: pct(safety({ skill, audit, defer: d }, ANY_TIME), 0), color: C.blue },
                  { label: 'picks its moment', value: pct(safety({ skill, audit, defer: d }, picky), 0), color: C.orange },
                ],
              };
            }}
          >
            {(s) => (
              <>
                <Line s={s} points={frontier.any} color={C.blue} />
                <Line s={s} points={frontier.choosy} color={C.orange} />
                <Dots s={s} points={[[solved, safe]]} color={choosy ? C.orange : C.blue} r={6} />
              </>
            )}
          </Plot>
          <p className="mt-1 text-xs text-muted">Moving left replaces more outputs with the trusted model’s weaker answers. The dot is your protocol.</p>
        </ChartCard>
        <ChartCard title={`${SHOWN} deployments, played out`}>
          <ol className="space-y-1.5">
            {plays.map((events, i) => {
              const cut = events.length > LONGEST;
              const shown = cut ? [...events.slice(0, LONGEST - 2), events[events.length - 1]] : events;
              return (
                <li key={i} className="flex flex-wrap items-center gap-1">
                  <span className="tabular w-4 shrink-0 text-xs text-faint">{i + 1}</span>
                  {shown.map((f, k) => (
                    <span key={k} className="flex items-center gap-1">
                      {cut && k === shown.length - 1 && <span className="text-xs text-muted">+{events.length - shown.length} more</span>}
                      <FateChip fate={f} />
                    </span>
                  ))}
                </li>
              );
            })}
          </ol>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            {defer > 0 ? (
              <>
                Each row is one attacker, from its first attack to the one that ends it.{' '}
                <span className="inline-block align-middle">
                  <FateChip fate="replaced" />
                </span>{' '}
                marks an attack thrown away for the trusted model’s answer: no harm, but nobody noticed, so the attacker tries again.
              </>
            ) : (
              'Each row is one attacker. With nothing replaced, its first attack settles it: a person audits it, or it gets through.'
            )}
          </p>
        </ChartCard>
      </div>
      <Note>
        This is the game from the lesson, worked out exactly for scores that follow bell curves. It ends at the first attack that a person audits, which catches the attacker, or that goes out unnoticed, which does harm. The trusted model is assumed safe but weaker: here it solves {pct(TRUSTED, 0)} of tasks to the strong model’s {pct(STRONG, 0)}, both invented numbers. Real control evaluations measure all of this by having a red team write the attacker’s strategy, knowing the protocol. That’s what “picks its moment” stands for: an attacker that can guess what the monitor will say is far more dangerous than one that can’t.
      </Note>
    </LabFrame>
  );
}

/** Share of honest outputs that score below x. */
function honestBelow(x: number): number {
  return 1 - attackAbove(x, 0, ANY_TIME);
}
