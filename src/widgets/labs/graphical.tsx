import { useMemo, useState } from 'react';
import { Check, CircleSlash, RotateCcw, Waypoints } from 'lucide-react';
import { C, useSafeId } from '@/components/charts';
import { Button, Segmented, Slider, Stat } from '@/components/ui';
import { pct } from '@/lib/format';
import { useMeasure } from '@/lib/hooks';
import { ALERT_NET, SALE_NET, dSeparated, junctions, posteriors, trails, withEntry, type Evidence, type Junction, type Net } from '@/lib/ml/bayesnet';
import { cn } from '@/lib/util';
import { ChartCard, LabFrame, Note, str, type WidgetProps } from '../common';

type NetId = 'alert' | 'sale';

interface Scene {
  net: Net;
  /** Node centres as fractions of the width, and in rows from the top. */
  at: Record<string, [number, number]>;
  rows: number;
  short: Record<string, string>;
  ask: string;
  about: string;
  /** Probabilities the learner can change: a variable, which entry of its table, and how to describe it. */
  knobs: { id: string; index: number; label: string; max: number }[];
}

const SCENES: Record<NetId, Scene> = {
  alert: {
    net: ALERT_NET,
    at: { B: [0.2, 0], M: [0.68, 0], D: [0.4, 1], L: [0.82, 1], A: [0.4, 2] },
    rows: 3,
    short: { B: 'Bug', M: 'Change', D: 'Drop', L: 'Latency', A: 'Alert' },
    ask: 'B',
    about: 'M',
    knobs: [
      { id: 'B', index: 0, label: 'How often there’s a bug', max: 0.5 },
      { id: 'A', index: 0, label: 'Alerts with no metric drop', max: 0.5 },
    ],
  },
  sale: {
    net: SALE_NET,
    at: { S: [0.5, 0], T: [0.24, 1], N: [0.76, 1], O: [0.2, 2], P: [0.68, 2] },
    rows: 3,
    short: { S: 'Sale', T: 'Traffic', N: 'New', O: 'Timeouts', P: 'Bad' },
    ask: 'T',
    about: 'N',
    knobs: [
      { id: 'S', index: 0, label: 'How often there’s a sale', max: 0.9 },
      { id: 'P', index: 0, label: 'Bad predictions on a quiet day', max: 0.5 },
    ],
  },
};

const ROW = 92;
const NODE_H = 54;

function NetView({ scene, net, evidence, beliefs, before, ask, about, onCycle }: { scene: Scene; net: Net; evidence: Evidence; beliefs: Record<string, number>; before: Record<string, number>; ask: string; about: string; onCycle: (id: string) => void }) {
  const [ref, width] = useMeasure<HTMLDivElement>();
  const arrow = useSafeId('net');
  const observed = new Set(Object.keys(evidence).filter((id) => id !== ask && id !== about));
  const nodeW = Math.min(128, width * 0.34);
  const pos = (id: string) => {
    const [fx, row] = scene.at[id];
    return { x: Math.min(width - nodeW / 2 - 3, Math.max(nodeW / 2 + 3, fx * width)), y: NODE_H / 2 + 4 + row * ROW };
  };
  const onTrail = new Map<string, boolean>();
  if (ask !== about)
    for (const t of trails(net, ask, about)) {
      const open = junctions(net, t, observed).every((j) => j.open);
      for (let i = 1; i < t.length; i++) for (const e of [`${t[i - 1]}${t[i]}`, `${t[i]}${t[i - 1]}`]) onTrail.set(e, open || onTrail.get(e) === true);
    }
  const height = (scene.rows - 1) * ROW + NODE_H + 8;
  return (
    <div ref={ref} className="w-full">
      {width > 0 && (
        <svg width={width} height={height} className="block" role="group" aria-label="The network. Tap a variable to say whether it happened.">
          <defs>
            {(['open', 'shut', 'plain'] as const).map((k) => (
              <marker key={k} id={`${arrow}-${k}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse" orient="auto">
                <path d="M0,0 L10,5 L0,10 z" fill={k === 'open' ? C.aqua : 'var(--am-faint)'} />
              </marker>
            ))}
          </defs>
          {net.flatMap((n) =>
            n.parents.map((p) => {
              const a = pos(p);
              const b = pos(n.id);
              // Stop at the edge of the child's box rather than at its centre.
              const dx = b.x - a.x;
              const dy = b.y - a.y;
              const t = Math.min((NODE_H / 2 + 3) / Math.abs(dy || 1e-6), (nodeW / 2 + 3) / Math.abs(dx || 1e-6));
              const state = onTrail.get(`${p}${n.id}`);
              const kind = state === undefined ? 'plain' : state ? 'open' : 'shut';
              return (
                <line
                  key={`${p}${n.id}`}
                  x1={a.x + dx * t}
                  y1={a.y + dy * t}
                  x2={b.x - dx * t}
                  y2={b.y - dy * t}
                  stroke={kind === 'open' ? C.aqua : 'var(--am-faint)'}
                  strokeWidth={kind === 'open' ? 3 : 1.6}
                  strokeDasharray={kind === 'shut' ? '5 4' : undefined}
                  markerEnd={`url(#${arrow}-${kind})`}
                />
              );
            }),
          )}
          {net.map((n) => {
            const { x, y } = pos(n.id);
            const known = evidence[n.id];
            const left = x - nodeW / 2;
            const topY = y - NODE_H / 2;
            const inner = nodeW - 16;
            const asked = n.id === ask || n.id === about;
            const ink = known === undefined ? 'var(--am-ink)' : 'var(--am-surface)';
            return (
              <g
                key={n.id}
                role="button"
                tabIndex={0}
                aria-label={`${n.name}: ${known === undefined ? `${pct(beliefs[n.id], 0)} likely` : known ? 'happened' : 'didn’t happen'}. Change what you know about it.`}
                onClick={() => onCycle(n.id)}
                onKeyDown={(e) => {
                  if (e.key !== 'Enter' && e.key !== ' ') return;
                  e.preventDefault();
                  onCycle(n.id);
                }}
                className="cursor-pointer outline-none focus-visible:[&>rect:first-child]:stroke-brand"
              >
                <rect x={left} y={topY} width={nodeW} height={NODE_H} rx={known === undefined ? 14 : 5} fill={known === undefined ? 'var(--am-surface-2)' : 'var(--am-ink)'} stroke={asked ? C.violet : 'var(--am-line-strong)'} strokeWidth={asked ? 3 : 1.4} />
                <text x={x} y={topY + 18} textAnchor="middle" fontSize={nodeW < 108 ? 11 : 12.5} fontWeight={700} fill={ink}>
                  {n.name}
                </text>
                {known === undefined ? (
                  <>
                    <rect x={left + 8} y={topY + 25} width={inner} height={6} rx={3} fill="var(--am-line-strong)" />
                    <rect x={left + 8} y={topY + 25} width={Math.max(3, inner * beliefs[n.id])} height={6} rx={3} fill={C.blue} />
                    <line x1={left + 8 + inner * before[n.id]} x2={left + 8 + inner * before[n.id]} y1={topY + 22} y2={topY + 34} stroke="var(--am-ink)" strokeWidth={2} />
                    <text x={x} y={topY + 47} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="var(--chart-text)" className="tabular">
                      {pct(beliefs[n.id], beliefs[n.id] < 0.1 ? 1 : 0)}
                    </text>
                  </>
                ) : (
                  <text x={x} y={topY + 38} textAnchor="middle" fontSize={12.5} fontWeight={600} fill={ink}>
                    {known ? '✓ yes' : '✗ no'}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

function explain(j: Junction, name: (id: string) => string): string {
  const v = name(j.node);
  if (j.kind === 'collider') {
    if (!j.open) return `Both lead into ${v}, and you don’t know whether it happened, or anything that it causes. Blocked.`;
    return j.through ? `Both lead into ${v}, and ${name(j.through)} tells you something about it. Now the causes compete to explain it. Open.` : `Both lead into ${v}, and you know about it. Now the causes compete to explain it. Open.`;
  }
  if (j.kind === 'fork') return j.open ? `${v} affects both, and you don’t know whether it happened. Open.` : `${v} affects both, but you already know about it. Blocked.`;
  return j.open ? `${v} passes the news along. Open.` : `${v} would pass the news along, but you already know about it. Blocked.`;
}

const KIND: Record<Junction['kind'], string> = { chain: 'Chain', fork: 'Fork', collider: 'Collider' };

/** Lesson props: `net` (alert | sale). */
export function BayesNetLab(props: WidgetProps) {
  const [netId, setNetId] = useState<NetId>(() => ((str(props, 'net', 'alert') as string) === 'sale' ? 'sale' : 'alert'));
  const scene = SCENES[netId];
  // What the learner knows, in the order they found it out.
  const [known, setKnown] = useState<{ id: string; value: 0 | 1 }[]>([]);
  const [ask, setAsk] = useState(scene.ask);
  const [about, setAbout] = useState(scene.about);
  const [knobs, setKnobs] = useState<Record<string, number>>({});

  const knobValue = (k: Scene['knobs'][number]) => knobs[`${netId}${k.id}`] ?? scene.net.find((n) => n.id === k.id)!.cpt[k.index];
  const net = useMemo(() => scene.knobs.reduce((acc, k) => withEntry(acc, k.id, k.index, knobs[`${netId}${k.id}`] ?? acc.find((n) => n.id === k.id)!.cpt[k.index]), scene.net), [scene, knobs, netId]);
  const evidence: Evidence = Object.fromEntries(known.map((k) => [k.id, k.value]));
  const before = useMemo(() => posteriors(net, {}), [net]);
  const beliefs = posteriors(net, evidence);
  // The routes are judged by everything else the learner knows, so that they also explain news already heard.
  const observed = new Set(known.map((k) => k.id).filter((id) => id !== ask && id !== about));
  const name = (id: string) => net.find((n) => n.id === id)!.name;

  const setValue = (id: string, value: 0 | 1 | null) =>
    setKnown((cur) => {
      if (value === null) return cur.filter((k) => k.id !== id);
      return cur.some((k) => k.id === id) ? cur.map((k) => (k.id === id ? { id, value } : k)) : [...cur, { id, value }];
    });
  const cycle = (id: string) => setValue(id, evidence[id] === undefined ? 1 : evidence[id] === 1 ? 0 : null);
  const chooseNet = (id: NetId) => {
    setNetId(id);
    setKnown([]);
    setAsk(SCENES[id].ask);
    setAbout(SCENES[id].about);
  };
  const chooseAsk = (id: string) => {
    if (id === about) setAbout(ask);
    setAsk(id);
  };
  const chooseAbout = (id: string) => {
    if (id === ask) setAsk(about);
    setAbout(id);
  };

  const steps = [{ label: 'Before you know anything', value: before[ask] }, ...known.map((k, i) => ({ label: `${name(k.id)}: ${k.value ? 'yes' : 'no'}`, value: posteriors(net, Object.fromEntries(known.slice(0, i + 1).map((e) => [e.id, e.value])))[ask] }))];
  const routes = trails(net, ask, about).map((t) => ({ t, js: junctions(net, t, observed) }));
  const settled = evidence[ask] !== undefined;
  const independent = dSeparated(net, ask, about, observed);
  const others = Object.fromEntries(known.filter((k) => k.id !== about).map((k) => [k.id, k.value]));
  const ifYes = posteriors(net, { ...others, [about]: 1 })[ask];
  const ifNo = posteriors(net, { ...others, [about]: 0 })[ask];
  const without = posteriors(net, others)[ask];
  const heard = evidence[about];
  const nodeOptions = net.map((n) => ({ value: n.id, label: scene.short[n.id] }));
  const change = beliefs[ask] - before[ask];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label={name(ask)} value={pct(beliefs[ask], 1)} sub={`started at ${pct(before[ask], 1)}`} tone="brand" />
          <Stat label="Things you know" value={`${known.length} of ${net.length}`} sub={known.length ? known.map((k) => scene.short[k.id]).join(', ') : 'tap a variable'} />
          <Stat label="Change so far" value={`${change > 0 ? '+' : change < 0 ? '−' : ''}${(100 * Math.abs(change)).toFixed(1)} pts`} sub="percentage points" />
          <Stat label={`${scene.short[ask]} and ${scene.short[about]}`} value={settled ? '—' : independent ? 'Independent' : 'Linked'} sub={settled ? `${scene.short[ask]} is known` : 'as things stand'} tone={!settled && !independent ? 'brand' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Network</div>
            <Segmented size="sm" value={netId} onChange={chooseNet} options={[{ value: 'alert', label: 'The alert' }, { value: 'sale', label: 'The big sale' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">What do you know?</div>
            <div className="space-y-1.5">
              {net.map((n) => (
                <div key={n.id} className="flex items-center justify-between gap-2">
                  <span className="text-sm text-ink-soft">{n.name}</span>
                  <Segmented size="sm" value={evidence[n.id] === undefined ? '?' : evidence[n.id] ? 'yes' : 'no'} onChange={(v: string) => setValue(n.id, v === '?' ? null : v === 'yes' ? 1 : 0)} options={[{ value: '?', label: '?' }, { value: 'yes', label: 'Yes' }, { value: 'no', label: 'No' }]} />
                </div>
              ))}
            </div>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">How likely is…</div>
            <Segmented size="sm" value={ask} onChange={chooseAsk} options={nodeOptions} />
            <div className="mt-2 mb-1.5 text-sm font-semibold text-ink-soft">…and would this change your mind?</div>
            <Segmented size="sm" value={about} onChange={chooseAbout} options={nodeOptions} />
          </div>
          <div className="space-y-4">
            {scene.knobs.map((k) => (
              <Slider key={k.id} label={k.label} value={knobValue(k)} min={0.01} max={k.max} step={0.01} onChange={(v) => setKnobs((cur) => ({ ...cur, [`${netId}${k.id}`]: v }))} format={(v) => pct(v, 0)} />
            ))}
          </div>
        </>
      }
      actions={
        <Button variant="secondary" size="sm" onClick={() => setKnown([])} disabled={!known.length}>
          <RotateCcw className="h-4 w-4" /> Forget everything
        </Button>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Tap what happened: yes, no, don’t know">
          <NetView scene={scene} net={net} evidence={evidence} beliefs={beliefs} before={before} ask={ask} about={about} onCycle={cycle} />
          <p className="mt-2 text-xs text-muted">
            Bars show how likely each thing is given what you know, and the tick marks where it started. The two variables you’re asking about have a violet outline. Thick green lines let news travel between them, and dashed ones don’t.
          </p>
        </ChartCard>
        <div className="space-y-4">
          <ChartCard title={`How likely is “${name(ask)}”?`}>
            <ol className="space-y-2.5">
              {steps.map((s, i) => (
                <li key={i}>
                  <div className="flex items-baseline justify-between gap-3 text-sm">
                    <span className={i === steps.length - 1 ? 'font-semibold text-ink' : 'text-muted'}>
                      {i > 0 && <span className="text-faint">then you learn </span>}
                      {s.label}
                    </span>
                    <span className="tabular font-semibold text-ink">{pct(s.value, 1)}</span>
                  </div>
                  <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-surface-2 dark:bg-line">
                    <div className="h-full rounded-full transition-[width] duration-500" style={{ width: pct(s.value), background: C.blue, opacity: i === steps.length - 1 ? 1 : 0.55 }} />
                  </div>
                </li>
              ))}
            </ol>
            {!known.length && <p className="mt-3 text-xs text-muted">Each thing you learn adds a line here.</p>}
          </ChartCard>
          <ChartCard title={`${heard === undefined ? 'Would' : 'Did'} news about “${name(about)}” change that?`}>
            {settled ? (
              <p className="text-sm text-muted">Nothing can: you already know about “{name(ask)}”. Set it back to “?” or ask about something else.</p>
            ) : (
              <>
                <div className={cn('flex items-start gap-2.5 rounded-xl border p-3 text-sm', independent ? 'border-line bg-surface-2/60' : 'border-brand/30 bg-brand/[0.07]')}>
                  {independent ? <CircleSlash className="mt-0.5 h-4 w-4 shrink-0 text-muted" /> : <Waypoints className="mt-0.5 h-4 w-4 shrink-0 text-brand-ink" />}
                  <span className="text-ink-soft">
                    {independent ? (
                      <>
                        <strong className="text-ink">No.</strong> It {heard === undefined ? 'would be' : 'is'} {pct(ifYes, 1)} either way: every route between them is blocked.
                      </>
                    ) : heard === undefined ? (
                      <>
                        <strong className="text-ink">Yes.</strong> It would go to {pct(ifYes, 1)} if you heard yes, and {pct(ifNo, 1)} if you heard no.
                      </>
                    ) : (
                      <>
                        <strong className="text-ink">Yes.</strong> Without it, you’d say {pct(without, 1)}. Hearing {heard ? 'yes' : 'no'} made it {pct(beliefs[ask], 1)}.
                      </>
                    )}
                  </span>
                </div>
                <ul className="mt-3 space-y-3">
                  {routes.map(({ t, js }) => {
                    const open = js.every((j) => j.open);
                    return (
                      <li key={t.join()} className="text-sm">
                        <div className="flex items-center gap-1.5 font-semibold text-ink">
                          {open ? <Check className="h-4 w-4 shrink-0" style={{ color: C.aqua }} /> : <CircleSlash className="h-4 w-4 shrink-0 text-faint" />}
                          <span>
                            {t.map((id, i) => (
                              <span key={id}>
                                {i > 0 && <span className="mx-1 text-faint">{net.find((n) => n.id === id)!.parents.includes(t[i - 1]) ? '→' : '←'}</span>}
                                {scene.short[id]}
                              </span>
                            ))}
                          </span>
                          <span className="text-xs font-normal text-muted">{open ? 'open' : 'blocked'}</span>
                        </div>
                        <ul className="mt-1 ml-5.5 space-y-0.5 text-xs text-muted">
                          {js.map((j) => (
                            <li key={j.node}>
                              <strong className="text-ink-soft">{KIND[j.kind]}</strong> at {name(j.node)}. {explain(j, name)}
                            </li>
                          ))}
                          {!js.length && <li>One directly affects the other, so nothing can block this route.</li>}
                        </ul>
                      </li>
                    );
                  })}
                </ul>
              </>
            )}
          </ChartCard>
        </div>
      </div>
      <Note>
        “The alert” is the network from the Bayesian networks lesson, and “The big sale” is a second one with made-up numbers and two routes between traffic and new customers. Every probability is exact: with only five yes-or-no variables, the lab adds up all 32 possible combinations. The routes come from the arrows alone (that’s d-separation). When every route is blocked, the numbers always agree that the news changes nothing, whatever the probabilities are. Real networks have hundreds of variables, where adding up every combination is hopeless and the methods in the inference lesson take over.
      </Note>
    </LabFrame>
  );
}
