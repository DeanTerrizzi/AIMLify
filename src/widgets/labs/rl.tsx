import { useMemo, useState } from 'react';
import { C, Line, Plot, SERIES } from '@/components/charts';
import { Button, Segmented, Slider, Stat } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { ACTION_ARROWS, argmax, BANDIT_LABELS, greedyPath, GRIDS, qLearning, runBandit, type BanditStrategy } from '@/lib/ml/rl';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';

/* -------------------------------- Gridworld --------------------------------- */

export function GridworldLab(props: WidgetProps) {
  const [layout, setLayout] = useState<string>(str(props, 'layout', 'cliff walk'));
  const [alpha, setAlpha] = useState(0.5);
  const [gamma, setGamma] = useState(0.95);
  const [epsilon, setEpsilon] = useState(0.1);
  const [state, setState] = useState<{ Q: number[][]; returns: number[]; key: string }>({ Q: [], returns: [], key: '' });
  const g = GRIDS[layout];
  const key = layout;
  const Q = state.key === key && state.Q.length ? state.Q : Array.from({ length: g.w * g.h }, () => [0, 0, 0, 0]);
  const returns = state.key === key ? state.returns : [];
  const train = (episodes: number) => {
    const rng = new Random(returns.length + 1);
    const res = qLearning(g, episodes, { alpha, gamma, epsilon, rng, Q: Q.map((r) => [...r]) });
    setState({ Q: res.Q, returns: [...returns, ...res.returns], key });
  };
  const reset = () => setState({ Q: [], returns: [], key });
  const path = greedyPath(g, Q);
  const values = Q.map((r) => Math.max(...r));
  const vmin = Math.min(...values);
  const vmax = Math.max(...values);
  const cell = props.compact ? 40 : 52;
  const smooth = returns.map((_, i) => {
    const w = returns.slice(Math.max(0, i - 19), i + 1);
    return w.reduce((s, v) => s + v, 0) / w.length;
  });
  const reached = path[path.length - 1] === g.goal;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Episodes" value={returns.length} />
          <Stat label="Recent average return" value={smooth.length ? fmt(smooth[smooth.length - 1], 1) : '—'} />
          <Stat label="Greedy path reaches goal?" value={reached ? `Yes, ${path.length - 1} steps` : 'Not yet'} tone={reached ? 'good' : 'bad'} />
          <Stat label="ε (exploration)" value={fmt(epsilon, 2)} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">World</div>
            <Segmented size="sm" value={layout} onChange={setLayout} options={Object.keys(GRIDS).map((k) => ({ value: k, label: k }))} />
          </div>
          <Slider label="Learning rate α" value={alpha} min={0.05} max={1} step={0.05} onChange={setAlpha} format={(v) => fmt(v, 2)} />
          <Slider label="Discount γ" value={gamma} min={0.5} max={0.99} step={0.01} onChange={setGamma} format={(v) => fmt(v, 2)} />
          <Slider label="Exploration ε" value={epsilon} min={0} max={0.5} step={0.01} onChange={setEpsilon} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => train(10)}>
            Train 10 episodes
          </Button>
          <Button variant="secondary" size="sm" onClick={() => train(200)}>
            Train 200
          </Button>
          <Button variant="ghost" size="sm" onClick={reset}>
            Reset
          </Button>
        </>
      }
    >
      <ChartCard title="Learned values (brighter = better) and the greedy policy">
        <div className="overflow-x-auto">
          <svg width={g.w * cell} height={g.h * cell} className="block" role="img" aria-label="Gridworld">
            {Array.from({ length: g.w * g.h }, (_, s) => {
              const x = (s % g.w) * cell;
              const y = Math.floor(s / g.w) * cell;
              const wall = g.walls.includes(s);
              const pit = g.pits.includes(s);
              const goal = s === g.goal;
              const v = vmax > vmin ? (values[s] - vmin) / (vmax - vmin) : 0;
              const onPath = path.includes(s);
              return (
                <g key={s}>
                  <rect x={x + 1} y={y + 1} width={cell - 2} height={cell - 2} rx={8} fill={wall ? 'var(--am-ink)' : pit ? C.red : goal ? C.green : 'var(--am-surface-2)'} fillOpacity={wall ? 0.75 : pit || goal ? 0.75 : 1} />
                  {!wall && !pit && !goal && <rect x={x + 1} y={y + 1} width={cell - 2} height={cell - 2} rx={8} fill={C.violet} fillOpacity={0.08 + 0.6 * v} />}
                  {onPath && !goal && <rect x={x + 3} y={y + 3} width={cell - 6} height={cell - 6} rx={7} fill="none" stroke={C.orange} strokeWidth={2.5} />}
                  {!wall && !pit && !goal && returns.length > 0 && (
                    <text x={x + cell / 2} y={y + cell / 2} dy="0.35em" textAnchor="middle" fontSize={cell * 0.38} fontWeight={800} fill="var(--am-ink)">
                      {ACTION_ARROWS[argmax(Q[s])]}
                    </text>
                  )}
                  {goal && (
                    <text x={x + cell / 2} y={y + cell / 2} dy="0.35em" textAnchor="middle" fontSize={cell * 0.4}>
                      🏁
                    </text>
                  )}
                  {pit && (
                    <text x={x + cell / 2} y={y + cell / 2} dy="0.35em" textAnchor="middle" fontSize={cell * 0.34} fill="#fff" fontWeight={800}>
                      −100
                    </text>
                  )}
                  {s === g.start && (
                    <text x={x + 6} y={y + 14} fontSize={11} fontWeight={800} fill="var(--am-ink)">
                      start
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </ChartCard>
      {returns.length > 1 && (
        <ChartCard title="Return per episode (20-episode moving average)">
          <Plot height={140} xDomain={[1, returns.length]} yDomain={[Math.min(...smooth) - 5, Math.max(...smooth) + 5]} xLabel="Episode">
            {(s) => <Line s={s} xs={smooth.map((_, i) => i + 1)} ys={smooth} color={C.violet} />}
          </Plot>
        </ChartCard>
      )}
      <Note>Each step costs −1, falling in a pit costs −100 and the goal pays +10. Q-learning updates Q(s, a) toward r + γ·max Q(s′, ·) and slowly propagates the goal's value backwards. On the cliff walk the greedy path hugs the cliff edge, the shortest route, because Q-learning learns the best policy as if it will stop exploring. Raise ε and training gets bumpier while it keeps exploring.</Note>
    </LabFrame>
  );
}

/* ----------------------------------- Bandits -------------------------------- */

const STRATEGIES: BanditStrategy[] = ['greedy', 'epsilon', 'ucb', 'thompson'];

export function BanditsLab(props: WidgetProps) {
  const [arms, setArms] = useState(num(props, 'arms', 5));
  const [steps, setSteps] = useState(1000);
  const [epsilon, setEpsilon] = useState(0.1);
  const [seed, reroll] = useSeed();
  const res = useMemo(() => {
    const rng = new Random(seed);
    const means = Array.from({ length: arms }, () => rng.uniform(0.2, 0.75));
    const runs = 40;
    const curves = STRATEGIES.map((strat) => {
      const avg = new Array(steps).fill(0);
      let bestShare = 0;
      for (let r = 0; r < runs; r++) {
        const out = runBandit(means, steps, strat, new Random(seed * 31 + r * 7 + strat.length), epsilon);
        out.regret.forEach((v, i) => (avg[i] += v / runs));
        bestShare += out.pulls[means.indexOf(Math.max(...means))] / steps / runs;
      }
      return { strat, avg, bestShare };
    });
    return { means, curves };
  }, [arms, steps, epsilon, seed]);
  const ymax = Math.max(...res.curves.map((c) => c.avg[c.avg.length - 1])) * 1.08;
  const sample = (a: number[]) => a.filter((_, i) => i % Math.max(1, Math.floor(steps / 200)) === 0);
  const xs = sample(Array.from({ length: steps }, (_, i) => i + 1));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          {res.curves.map((c, k) => (
            <Stat key={c.strat} label={`${BANDIT_LABELS[c.strat]}: best arm share`} value={pct(c.bestShare, 0)} tone={k === 3 ? 'brand' : undefined} />
          ))}
        </>
      }
      controls={
        <>
          <Slider label="Arms (variants)" value={arms} min={2} max={10} onChange={setArms} />
          <Slider label="Pulls (users)" value={steps} min={100} max={4000} step={100} onChange={setSteps} />
          <Slider label="ε for ε-greedy" value={epsilon} min={0.01} max={0.5} step={0.01} onChange={setEpsilon} format={(v) => fmt(v, 2)} />
          <div className="space-y-1 text-xs text-muted">
            {res.means.map((m, i) => (
              <div key={i} className="flex justify-between">
                <span>Arm {i + 1}</span>
                <span className={`font-mono tabular ${m === Math.max(...res.means) ? 'font-bold text-good-ink' : 'text-ink'}`}>{pct(m, 1)} success</span>
              </div>
            ))}
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New arms" />}
    >
      <ChartCard title="Cumulative regret (average of 40 runs): lower is better">
        <Plot height={props.compact ? 240 : 290} xDomain={[1, steps]} yDomain={[0, ymax]} xLabel="Pull" legend={STRATEGIES.map((s, i) => ({ label: BANDIT_LABELS[s], color: SERIES[i] }))}>
          {(s) => (
            <>
              {res.curves.map((c, i) => (
                <Line key={c.strat} s={s} xs={xs} ys={sample(c.avg)} color={SERIES[i]} />
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Regret is the reward lost by not always pulling the best arm. Pure greedy locks onto an early lucky arm, and its regret grows in a straight line forever. ε-greedy keeps exploring at a fixed rate, so it also grows linearly, just more slowly. UCB and Thompson sampling explore in proportion to their uncertainty, so their regret flattens out. Recommenders and adaptive A/B tests use the same ideas.</Note>
    </LabFrame>
  );
}
