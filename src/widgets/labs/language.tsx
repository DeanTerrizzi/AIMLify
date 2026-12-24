import { useMemo, useState } from 'react';
import { Flag, Pause, Play, RotateCcw } from 'lucide-react';
import { Bars, C, Dots, Plot, SERIES } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useInterval, useSeed } from '@/lib/hooks';
import { attention, beamSearch, bpeEncode, bpeTrain, cooccurrence, cosine, crossEntropy, EOS, exhaustiveBest, nextDist, ppmi, sampleToken, shapeDist, tableModel, topEigen, trainNgram, TRANSLATION_TABLE, type BeamCandidate, type ScoredHypothesis } from '@/lib/ml/language';
import { alphaBar, ddimSample, makeShape, noisy, type Shape2D } from '@/lib/ml/generative';
import type { Vec2 } from '@/lib/ml/models';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';
import { CellGrid } from './viz';
import { EMBEDDING_SENTENCES, EMBEDDING_WORDS, HELD_OUT, STORY } from './corpora';

/* -------------------------------- Tokeniser --------------------------------- */

export function TokenizerLab(props: WidgetProps) {
  const [merges, setMerges] = useState(num(props, 'merges', 60));
  const [text, setText] = useState<string>(str(props, 'text', 'The tokenizer splits unbelievably rare words into smaller pieces.'));
  const learned = useMemo(() => bpeTrain(STORY, 400), []);
  const active = learned.slice(0, merges);
  const tokens = bpeEncode(text, active);
  const baseChars = new Set(STORY).size;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Characters" value={text.length} />
          <Stat label="Tokens" value={tokens.length} tone="brand" />
          <Stat label="Characters per token" value={fmt(text.length / Math.max(1, tokens.length), 2)} />
          <Stat label="Vocabulary size" value={baseChars + merges} sub={`${baseChars} characters + ${merges} merges`} />
        </>
      }
      controls={
        <>
          <Slider label="Merges learned" value={merges} min={0} max={learned.length} onChange={setMerges} hint="More merges → bigger vocabulary → fewer tokens per text." />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Your text</div>
            <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} className="w-full rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink outline-none focus:border-brand" />
          </div>
        </>
      }
    >
      <ChartCard title="How the model sees your text (· marks a space)">
        <div className="flex flex-wrap gap-1.5 font-mono text-sm">
          {tokens.map((t, i) => (
            <span key={i} className="rounded-md px-1.5 py-0.5 text-ink" style={{ background: `color-mix(in oklab, ${SERIES[i % 6]} 22%, transparent)` }}>
              {t.replace(/ /g, '·').replace(/\n/g, '↵')}
            </span>
          ))}
        </div>
      </ChartCard>
      <ChartCard title="The first merges learned from the training text">
        <div className="flex flex-wrap gap-1.5 font-mono text-xs">
          {learned.slice(0, Math.min(merges, 40)).map(([a, b], i) => (
            <span key={i} className="rounded-md border border-line px-1.5 py-0.5 text-ink-soft">
              {i + 1}. {(a + '+' + b).replace(/ /g, '·')}
            </span>
          ))}
          {merges === 0 && <span className="text-muted">No merges yet: every character is its own token.</span>}
        </div>
      </ChartCard>
      <Note>Byte-pair encoding starts from single characters and repeatedly fuses the most frequent adjacent pair. Words common in the training text become single tokens, while rare words split into familiar pieces, so nothing is ever out of vocabulary. Token counts drive cost and context length, which is why "unbelievably" and code cost more than "the".</Note>
    </LabFrame>
  );
}

/* -------------------------------- Embeddings -------------------------------- */

const GROUP_COLORS: Record<string, string> = { animals: SERIES[0], farm: SERIES[5], royalty: SERIES[4], food: SERIES[1], transport: SERIES[2], 'machine learning': SERIES[6] };

export function EmbeddingsLab(props: WidgetProps) {
  const [windowSize, setWindowSize] = useState(num(props, 'window', 2));
  const [dims, setDims] = useState(8);
  const [word, setWord] = useState('cat');
  const emb = useMemo(() => {
    const sents = EMBEDDING_SENTENCES.map((s) => s.split(' '));
    const { vocab, M } = cooccurrence(sents, windowSize);
    const P = ppmi(M);
    const { values, vectors } = topEigen(P, 12, new Random(4), 150);
    const vec = (w: string) => {
      const i = vocab.indexOf(w);
      return vectors.map((v, k) => v[i] * Math.sqrt(Math.abs(values[k])));
    };
    const words = Object.keys(EMBEDDING_WORDS).filter((w) => vocab.includes(w));
    return { vec, words };
  }, [windowSize]);
  const V = (w: string) => emb.vec(w).slice(0, dims);
  // Project the (unit-length) vectors onto their top two principal components so every group spreads out.
  const pts = useMemo(() => {
    const unit = emb.words.map((w) => {
      const v = emb.vec(w).slice(0, dims);
      const n = Math.hypot(...v) || 1;
      return v.map((x) => x / n);
    });
    const mean = unit[0].map((_, j) => unit.reduce((sum, v) => sum + v[j], 0) / unit.length);
    const centred = unit.map((v) => v.map((x, j) => x - mean[j]));
    const cov = mean.map((_, a) => mean.map((__, b) => centred.reduce((sum, v) => sum + v[a] * v[b], 0)));
    const { vectors } = topEigen(cov, 2, new Random(1), 120);
    const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0);
    return emb.words.map((w, i) => ({ w, p: [dot(centred[i], vectors[0]), dot(centred[i], vectors[1])] as Vec2 }));
  }, [emb, dims]);
  const xs = pts.map((p) => p.p[0]);
  const ys = pts.map((p) => p.p[1]);
  const pad = (lo: number, hi: number) => [lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.12] as [number, number];
  const neighbours = emb.words
    .filter((w) => w !== word)
    .map((w) => ({ w, sim: cosine(V(word), V(w)) }))
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 6);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Sentences" value={EMBEDDING_SENTENCES.length} />
          <Stat label="Dimensions used" value={dims} />
          <Stat label={`Nearest to “${word}”`} value={neighbours[0]?.w ?? '—'} tone="brand" />
          <Stat label="Cosine similarity" value={fmt(neighbours[0]?.sim ?? 0, 2)} />
        </>
      }
      controls={
        <>
          <Slider label="Context window" value={windowSize} min={1} max={4} onChange={setWindowSize} hint="How many words either side count as context." />
          <Slider label="Embedding dimensions" value={dims} min={2} max={12} onChange={setDims} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Pick a word</div>
            <div className="flex flex-wrap gap-1">
              {emb.words.map((w) => (
                <button key={w} type="button" onClick={() => setWord(w)} className={`rounded-md border px-1.5 py-0.5 text-xs font-semibold ${w === word ? 'border-brand bg-surface-2 text-ink' : 'border-line text-ink-soft'}`}>
                  {w}
                </button>
              ))}
            </div>
          </div>
        </>
      }
    >
      <ChartCard title="Words placed by the company they keep (2-D projection of the vectors)">
        <Plot height={props.compact ? 280 : 340} xDomain={pad(Math.min(...xs), Math.max(...xs))} yDomain={pad(Math.min(...ys), Math.max(...ys))} legend={Object.entries(GROUP_COLORS).map(([g, c]) => ({ label: g, color: c, kind: 'dot' as const }))}>
          {(s) => (
            <>
              {pts.map(({ w, p }) => (
                <g key={w} onClick={() => setWord(w)} style={{ cursor: 'pointer' }}>
                  <circle cx={s.x(p[0])} cy={s.y(p[1])} r={w === word ? 6 : 4} fill={GROUP_COLORS[EMBEDDING_WORDS[w]]} stroke={w === word ? 'var(--am-ink)' : 'none'} strokeWidth={2} />
                  <text x={s.x(p[0]) + 7} y={s.y(p[1])} dy="0.32em" fontSize={11} fontWeight={w === word ? 800 : 600} fill="var(--am-ink-soft)">
                    {w}
                  </text>
                </g>
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title={`Nearest neighbours of “${word}” (cosine similarity in ${dims} dimensions)`}>
        <div className="space-y-1.5 text-sm">
          {neighbours.map((n) => (
            <div key={n.w} className="grid grid-cols-[90px_1fr_48px] items-center gap-2">
              <span className="font-semibold text-ink">{n.w}</span>
              <div className="h-2.5 rounded-full bg-surface-2">
                <div className="h-2.5 rounded-full" style={{ width: `${Math.max(2, n.sim * 100)}%`, background: GROUP_COLORS[EMBEDDING_WORDS[n.w]] }} />
              </div>
              <span className="text-right font-mono text-xs text-muted tabular">{fmt(n.sim, 2)}</span>
            </div>
          ))}
        </div>
      </ChartCard>
      <Note>These vectors come from counting which words appear near each other (PPMI), then compressing the counts with an eigen-decomposition: "you shall know a word by the company it keeps". Word2vec and the embedding layers of transformers learn the same kind of geometry from billions of words, which is why their neighbourhoods are far richer than this 42-sentence toy.</Note>
    </LabFrame>
  );
}

/* --------------------------------- Attention -------------------------------- */

const SENTENCE = ['The', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired'];
// Features: [noun, animal, object, pronoun, verb, function word]
const FEATURES = [
  [0, 0, 0, 0, 0, 1],
  [1, 1, 0, 0, 0, 0],
  [0, 0, 0, 0, 1, 0],
  [0, 0, 0, 0, 0, 1],
  [0, 0, 0, 0, 0, 1],
  [1, 0, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 1],
  [0, 0, 0, 1, 0, 0],
  [0, 0, 0, 0, 1, 0],
  [0, 0, 0, 0, 0, 0],
];

type Head = 'coreference' | 'previous' | 'sink';

function headQK(head: Head): { Q: number[][]; K: number[][] } {
  const T = SENTENCE.length;
  if (head === 'previous') {
    // Query i looks for key i − 1: one-hot positions, shifted.
    const Q = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, k) => (k === i ? 6 : 0)));
    const K = Array.from({ length: T }, (_, j) => Array.from({ length: T }, (_, k) => (k === j + 1 ? 1 : 0)));
    return { Q, K };
  }
  if (head === 'sink') {
    const Q = Array.from({ length: T }, () => [5]);
    const K = Array.from({ length: T }, (_, j) => [j === 0 ? 1 : 0]);
    return { Q, K };
  }
  // Pronouns look for animals; verbs look for nouns.
  const Q = FEATURES.map((f) => [4 * f[3] + 2.5 * f[4], 4 * f[3], 0, 0, 0, 0]);
  const K = FEATURES.map((f) => [f[0], f[1], f[2], f[3], f[4], f[5]]);
  return { Q, K };
}

export function AttentionLab(props: WidgetProps) {
  const [head, setHead] = useState<Head>(str(props, 'head', 'coreference'));
  const [causal, setCausal] = useState(true);
  const [scale, setScale] = useState(true);
  const [temperature, setTemperature] = useState(1);
  const [query, setQuery] = useState(7);
  const { Q, K } = headQK(head);
  const V = FEATURES;
  const res = attention(Q, K, V, { causal, scale, temperature });
  const row = res.weights[query];
  const entropy = -row.reduce((s, p) => s + (p > 0 ? p * Math.log2(p) : 0), 0);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Query token" value={`“${SENTENCE[query]}”`} />
          <Stat label="Attends most to" value={`“${SENTENCE[row.indexOf(Math.max(...row))]}”`} tone="brand" />
          <Stat label="Top weight" value={pct(Math.max(...row), 0)} />
          <Stat label="Attention entropy" value={`${fmt(entropy, 2)} bits`} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Head</div>
            <Segmented size="sm" value={head} onChange={setHead} options={[{ value: 'coreference', label: 'Who is "it"?' }, { value: 'previous', label: 'Previous token' }, { value: 'sink', label: 'First token' }]} />
          </div>
          <Toggle checked={causal} onChange={setCausal} label="Causal mask" description="Each token may only look at itself and earlier tokens, as in GPT-style models." />
          <Toggle checked={scale} onChange={setScale} label="Scale scores by 1/√d" />
          <Slider label="Softmax temperature" value={temperature} min={0.2} max={4} step={0.1} onChange={setTemperature} format={(v) => fmt(v, 1)} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Query token</div>
            <div className="flex flex-wrap gap-1">
              {SENTENCE.map((w, i) => (
                <button key={i} type="button" onClick={() => setQuery(i)} className={`rounded-md border px-1.5 py-0.5 text-xs font-semibold ${i === query ? 'border-brand bg-surface-2 text-ink' : 'border-line text-ink-soft'}`}>
                  {w}
                </button>
              ))}
            </div>
          </div>
        </>
      }
    >
      <ChartCard title="Attention weights: row = query, column = key (tap a row)">
        <div className="overflow-x-auto">
          <div className="inline-grid grid-cols-[64px_auto] gap-1">
            <div />
            <div className="flex gap-px pl-0.5 text-[10px] font-semibold text-muted">
              {SENTENCE.map((w, i) => (
                <span key={i} className="w-[29px] truncate text-center">
                  {w}
                </span>
              ))}
            </div>
            <div className="flex flex-col gap-px pt-0.5 text-right text-[11px] font-semibold text-muted">
              {SENTENCE.map((w, i) => (
                <button key={i} type="button" onClick={() => setQuery(i)} className={`h-[29px] pr-1 text-right ${i === query ? 'text-ink' : ''}`}>
                  {w}
                </button>
              ))}
            </div>
            <CellGrid values={res.weights} size={28} label={(_, __, v) => (v >= 0.1 ? fmt(v * 100, 0) : null)} highlight={(r) => r === query} onCellClick={(r) => setQuery(r)} color={C.violet} />
          </div>
        </div>
      </ChartCard>
      <ChartCard title={`softmax(q·k / √d) for “${SENTENCE[query]}”`}>
        <Plot height={150} xDomain={[-0.5, SENTENCE.length - 0.5]} yDomain={[0, 1]} xTickValues={SENTENCE.map((_, i) => i)} xFormat={(v) => SENTENCE[Math.round(v)] ?? ''} yFormat={(v) => pct(v, 0)}>
          {(s) => <Bars s={s} bars={row.map((p, i) => ({ x0: i - 0.38, x1: i + 0.38, y: p }))} color={C.violet} />}
        </Plot>
      </ChartCard>
      <Note>Each query is compared with every key by a dot product, the scores are softmaxed into weights, and the output is the weighted average of the values. Different heads learn different jobs: these three use hand-set weights to show patterns found in real trained models (resolving what "it" refers to, copying the previous token, and parking attention on the first token). Lower temperature sharpens attention; the causal mask hides the future.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Sampling & decoding ------------------------- */

export function SamplingLab(props: WidgetProps) {
  const [order, setOrder] = useState(num(props, 'order', 4));
  const [temperature, setTemperature] = useState(num(props, 'temperature', 1));
  const [topK, setTopK] = useState(0);
  const [topP, setTopP] = useState(1);
  const [text, setText] = useState('The model ');
  const [running, setRunning] = useState(false);
  const [seed] = useSeed();
  const [rng] = useState(() => new Random(seed));
  const model = useMemo(() => trainNgram(STORY, order), [order]);
  const ctx = text.slice(Math.max(0, text.length - order));
  const raw = nextDist(model, ctx);
  const shaped = shapeDist(raw, { temperature, topK: topK || undefined, topP });
  const add = (n: number) => {
    let t = text;
    for (let i = 0; i < n; i++) {
      const d = shapeDist(nextDist(model, t.slice(Math.max(0, t.length - order))), { temperature, topK: topK || undefined, topP });
      if (!d.length) break;
      t += sampleToken(d, rng);
    }
    setText(t.length > 1200 ? t.slice(-1200) : t);
  };
  useInterval(() => add(3), running ? 60 : null);
  const ppl = useMemo(() => Math.exp(crossEntropy(model, HELD_OUT)), [model]);
  const show = shaped.slice(0, 12);
  const rawP = (tok: string) => raw.find((r) => r.token === tok)?.p ?? 0;
  const label = (t: string) => (t === ' ' ? '␣' : t === '\n' ? '↵' : t);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Context used" value={`“${ctx.replace(/\n/g, '↵')}”`} />
          <Stat label="Candidates kept" value={shaped.length} />
          <Stat label="Top choice" value={shaped[0] ? `${label(shaped[0].token)} (${pct(shaped[0].p, 0)})` : '—'} tone="brand" />
          <Stat label="Perplexity on new text" value={fmt(ppl, 1)} sub="lower is better" />
        </>
      }
      controls={
        <>
          <Slider label="Context length (n-gram order)" value={order} min={1} max={8} onChange={setOrder} hint="Longer contexts write more fluently but copy the training text more." />
          <Slider label="Temperature" value={temperature} min={0.05} max={2.5} step={0.05} onChange={setTemperature} format={(v) => fmt(v, 2)} />
          <Slider label="Top-k (0 = off)" value={topK} min={0} max={20} onChange={setTopK} />
          <Slider label="Top-p (nucleus)" value={topP} min={0.1} max={1} step={0.05} onChange={setTopP} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => add(1)}>
            Next character
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRunning((r) => !r)}>
            {running ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {running ? 'Stop' : 'Generate'}
          </Button>
          <Button variant="ghost" size="sm" onClick={() => setText('The model ')}>
            <RotateCcw className="h-4 w-4" /> Reset
          </Button>
        </>
      }
    >
      <ChartCard title="Generated text">
        <div className="max-h-40 overflow-y-auto rounded-xl bg-surface-2/60 p-3 font-mono text-sm whitespace-pre-wrap text-ink">
          {text}
          <span className="animate-pulse text-brand-ink">▍</span>
        </div>
      </ChartCard>
      <ChartCard title="Next-character probabilities: model (faint) vs after temperature, top-k and top-p">
        <Plot height={170} xDomain={[-0.5, Math.max(1, show.length) - 0.5]} yDomain={[0, Math.max(0.2, ...show.map((d) => Math.max(d.p, rawP(d.token)))) * 1.08]} xTickValues={show.map((_, i) => i)} xFormat={(v) => label(show[Math.round(v)]?.token ?? '')} yFormat={(v) => pct(v, 0)}>
          {(s) => (
            <>
              <Bars s={s} bars={show.map((d, i) => ({ x0: i - 0.4, x1: i + 0.4, y: rawP(d.token) }))} color="var(--am-line-strong)" />
              <Bars s={s} bars={show.map((d, i) => ({ x0: i - 0.25, x1: i + 0.25, y: d.p }))} color={C.blue} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>This is a tiny character model that counts what followed each context in about 2,000 characters of training text, but it decodes exactly as a large language model does. Temperature below 1 sharpens the distribution (safer, more repetitive); above 1 flattens it (creative, then nonsense). Top-k keeps the k likeliest options and top-p the smallest set that covers probability p.</Note>
    </LabFrame>
  );
}

/* --------------------------------- Diffusion -------------------------------- */

export function DiffusionLab(props: WidgetProps) {
  const [shape, setShape] = useState<Shape2D>(str(props, 'shape', 'spiral'));
  const [steps, setSteps] = useState(num(props, 'steps', 40));
  const [blur, setBlur] = useState(1);
  const [frame, setFrame] = useState(0);
  const [seed, reroll] = useSeed();
  const data = useMemo(() => makeShape(shape, 160, new Random(seed)), [shape, seed]);
  const history = useMemo(() => ddimSample(data, 220, steps, new Random(seed + 7), blur), [data, steps, blur, seed]);
  const k = Math.min(frame, steps);
  const t = 1 - k / steps;
  const forward = useMemo(() => {
    const rng = new Random(seed + 3);
    return data.map((d) => noisy(d, t, [rng.normal(0, 1), rng.normal(0, 1)]));
  }, [data, t, seed]);
  const current = history[k];
  const dist = (p: Vec2) => Math.min(...data.map((d) => Math.hypot(d[0] - p[0], d[1] - p[1])));
  const meanDist = current.reduce((s, p) => s + dist(p), 0) / current.length;
  const lim: [number, number] = [-2.6, 2.6];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Noise level t" value={fmt(t, 2)} />
          <Stat label="Signal kept √ᾱ" value={fmt(Math.sqrt(alphaBar(Math.max(t, 1e-3))), 3)} />
          <Stat label="Step" value={`${k} of ${steps}`} tone="brand" />
          <Stat label="Avg. distance to a training point" value={fmt(meanDist, 3)} sub={k === steps && blur <= 1.05 ? 'memorising' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Training data</div>
            <Segmented size="sm" value={shape} onChange={setShape} options={[{ value: 'spiral', label: 'Spiral' }, { value: 'moons', label: 'Moons' }, { value: 'ring', label: 'Ring' }, { value: 'smile', label: 'Smile' }]} />
          </div>
          <Slider label="Denoising step" value={frame} min={0} max={steps} onChange={setFrame} format={(v) => `${v}/${steps}`} hint="Drag from noise (0) to data." />
          <Slider label="Sampling steps" value={steps} min={4} max={100} onChange={(v) => { setSteps(v); setFrame(Math.min(frame, v)); }} />
          <Slider label="Denoiser blur" value={blur} min={1} max={3} step={0.05} onChange={setBlur} format={(v) => `${fmt(v, 2)}×`} hint="1× is the perfect denoiser for the training set." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data & noise" />}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ChartCard title="Forward: noise destroys the data">
          <Plot height={props.compact ? 220 : 260} xDomain={lim} yDomain={lim}>
            {(s) => <Dots s={s} points={forward} color={C.blue} r={2.6} opacity={0.8} />}
          </Plot>
        </ChartCard>
        <ChartCard title="Reverse: denoising turns noise into data">
          <Plot height={props.compact ? 220 : 260} xDomain={lim} yDomain={lim}>
            {(s) => (
              <>
                <Dots s={s} points={data} color="var(--am-line-strong)" r={2} ring={false} />
                <Dots s={s} points={current} color={C.orange} r={2.6} opacity={0.85} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>Training teaches a network to predict the clean point from a noisy one at every noise level. Here we skip the network and use the mathematically perfect denoiser for these 160 points, so sampling is exact, and it reproduces the training points almost one for one. A real model's imperfect, smoother denoiser is what lets it generalise; raise the blur to see samples fill in the shape instead of copying it.</Note>
    </LabFrame>
  );
}

/* -------------------------------- Beam search -------------------------------- */

const TRANSLATION = tableModel(TRANSLATION_TABLE);
const BEAM_MAX_LEN = 8;
const SHOWN_PRUNED = 3;

const words = (tokens: readonly string[]) => tokens.filter((t) => t !== EOS).join(' ');

function verdict(tokens: readonly string[]): { label: string; good: boolean } {
  const text = words(tokens);
  if (text === 'the black cat sleeps') return { label: 'matches reference', good: true };
  if (text === 'the black cat is sleeping') return { label: 'also correct', good: true };
  if (text === '') return { label: 'empty output', good: false };
  if (!tokens.includes('black')) return { label: 'dropped “black”', good: false };
  if (tokens[0] === 'a') return { label: 'wrong article', good: false };
  return { label: 'not quite right', good: false };
}

function Sentence({ tokens }: { tokens?: readonly string[] }) {
  if (!tokens) return <span className="text-faint">no finished output</span>;
  const text = words(tokens);
  return text ? <span className="font-semibold text-ink">“{text}”</span> : <span className="font-semibold text-bad-ink italic">(empty translation)</span>;
}

function EndToken({ muted }: { muted?: boolean }) {
  return <span className={cn('rounded px-1 font-mono text-[11px]', muted ? 'bg-surface-2' : 'bg-brand/15 text-brand-ink')}>end</span>;
}

function CandidateRow({ c }: { c: BeamCandidate }) {
  const last = c.tokens[c.tokens.length - 1];
  const pruned = c.status === 'pruned';
  return (
    <li className={cn('flex items-center gap-2 rounded-lg px-2 py-1 text-sm', pruned ? 'text-faint' : 'bg-surface-2 text-ink-soft')}>
      {c.status === 'finished' ? (
        <Flag className="h-3.5 w-3.5 shrink-0 text-brand" aria-label="finished" />
      ) : (
        <span className={cn('h-2 w-2 shrink-0 rounded-full', pruned ? 'border border-current' : 'bg-brand')} aria-label={pruned ? 'pruned' : 'kept'} />
      )}
      <span className={cn('min-w-0 flex-1 leading-snug break-words', pruned && 'line-through decoration-1')}>
        {c.tokens.slice(0, -1).join(' ')} {last === EOS ? <EndToken muted={pruned} /> : <strong className={pruned ? 'font-medium' : 'text-ink'}>{last}</strong>}
      </span>
      <span className="shrink-0 text-xs tabular">{fmt(c.logp, 2)}</span>
    </li>
  );
}

function OutputRow({ label, h, highlight }: { label: string; h?: ScoredHypothesis; highlight?: boolean }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 rounded-xl px-3 py-2', highlight ? 'bg-brand/10 ring-1 ring-brand/30' : 'bg-surface-2')}>
      <div className="min-w-0">
        <div className="text-xs text-muted">{label}</div>
        <div className="leading-snug break-words">
          <Sentence tokens={h?.tokens} />
        </div>
      </div>
      {h && (
        <div className="shrink-0 text-right text-xs text-muted tabular">
          <div>
            log P <span className="text-ink-soft">{fmt(h.logp, 2)}</span>
          </div>
          <div>
            score <span className="text-ink-soft">{fmt(h.score, 3)}</span>
          </div>
        </div>
      )}
    </div>
  );
}

export function BeamSearchLab(props: WidgetProps) {
  const [width, setWidth] = useState(num(props, 'width', 2));
  const [alpha, setAlpha] = useState(num(props, 'alpha', 0));
  const result = useMemo(() => beamSearch(TRANSLATION, width, BEAM_MAX_LEN, alpha), [width, alpha]);
  const greedy = useMemo(() => beamSearch(TRANSLATION, 1, BEAM_MAX_LEN, alpha).best, [alpha]);
  const exact = useMemo(() => exhaustiveBest(TRANSLATION, BEAM_MAX_LEN, alpha), [alpha]);
  const best = result.best;
  const searchError = Boolean(best && exact && best.score < exact.score - 1e-12);
  const v = best ? verdict(best.tokens) : { label: 'no output', good: false };
  const length = best?.tokens.length ?? 0;

  // The step-by-step card sits below the frame, so on a phone the sliders come before the long list.
  return (
    <div className="space-y-6">
      <LabFrame
        compact={props.compact}
        stats={
          <>
            <Stat label="Translation" value={v.good ? 'right' : 'wrong'} sub={v.label} tone={v.good ? 'good' : 'bad'} />
            <Stat label="Search error" value={searchError ? 'yes' : 'no'} sub={searchError ? 'missed best score' : 'found best score'} tone={searchError ? 'bad' : 'good'} />
            <Stat label="Output log P" value={best ? fmt(best.logp, 2) : '—'} sub={best ? `${length} token${length === 1 ? '' : 's'} incl. end` : undefined} />
            <Stat label="Candidates scored" value={result.scored} sub="cost of the search" />
          </>
        }
        controls={
          <>
            <div className="rounded-xl bg-surface-2 px-3 py-2 text-sm">
              <div className="text-xs text-muted">Translate from French</div>
              <div className="font-semibold text-ink">« le chat noir dort »</div>
              <div className="mt-1 text-xs text-muted">
                Reference: <span className="text-ink-soft">the black cat sleeps</span>
              </div>
            </div>
            <Slider label="Beam width b" value={width} min={1} max={5} onChange={setWidth} hint="How many partial translations survive each step. 1 is greedy decoding." />
            <Slider label="Length penalty α" value={alpha} min={0} max={1.5} step={0.1} onChange={setAlpha} format={(x) => fmt(x, 1)} hint="Finished translations are ranked by log P divided by length to the power α." />
          </>
        }
      >
        <ChartCard title="Outputs">
          <div className="grid gap-2">
            <OutputRow label={`Beam search, b = ${width}`} h={best} highlight />
            <OutputRow label="Greedy, b = 1" h={greedy} />
            <OutputRow label="Best possible, trying every sequence" h={exact} />
          </div>
        </ChartCard>
      </LabFrame>
      <ChartCard title="The search, step by step">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {result.steps.map((step, t) => {
            const kept = step.candidates.filter((c) => c.status !== 'pruned');
            const pruned = step.candidates.filter((c) => c.status === 'pruned');
            return (
              <div key={t} className="rounded-xl border border-line p-2">
                <div className="mb-1.5 flex items-baseline justify-between px-1 text-xs text-muted">
                  <span className="font-semibold text-ink-soft">Step {t + 1}</span>
                  <span>
                    keeps {step.slots} of {step.candidates.length}
                  </span>
                </div>
                <ul className="grid gap-1">
                  {[...kept, ...pruned.slice(0, SHOWN_PRUNED)].map((c) => (
                    <CandidateRow key={c.tokens.join(' ')} c={c} />
                  ))}
                </ul>
                {pruned.length > SHOWN_PRUNED && <div className="mt-1 px-2 text-xs text-faint">+ {pruned.length - SHOWN_PRUNED} more pruned</div>}
              </div>
            );
          })}
        </div>
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-brand" /> kept
          </span>
          <span className="inline-flex items-center gap-1.5">
            <Flag className="h-3.5 w-3.5 text-brand" /> finished
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full border border-current" /> pruned
          </span>
          <span>numbers: total log-probability so far</span>
        </div>
      </ChartCard>
      <Note>
        The model is a small table of next-word probabilities. At every step, beam search extends each surviving partial translation by every possible next word, ranks the candidates by total log-probability, and keeps the best. A candidate that ends is finished and gives up its place, so the beam shrinks. The finished translations are then ranked by log P divided by length<sup>α</sup>. Every word multiplies in a probability below 1, so without the length penalty, shorter outputs win, and this model, like real translation models, gives the empty translation more probability than any full sentence.
      </Note>
    </div>
  );
}
