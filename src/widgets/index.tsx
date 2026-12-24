import { lazy, Suspense, useEffect, useMemo, useRef, type ComponentType, type KeyboardEvent, type LazyExoticComponent } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, LoaderCircle } from 'lucide-react';
import { Icon } from '@/content/icons';
import { useProgress } from '@/store/progress';
import { WidgetErrorBoundary, type WidgetProps } from './common';
import { labById } from './registry';

type Loader = () => Promise<Record<string, unknown>>;
const probability: Loader = () => import('./labs/probability');
const math: Loader = () => import('./labs/math');
const classic: Loader = () => import('./labs/classic');
const neural: Loader = () => import('./labs/neural');
const language: Loader = () => import('./labs/language');
const systems: Loader = () => import('./labs/systems');
const evaluation: Loader = () => import('./labs/evaluation');
const rl: Loader = () => import('./labs/rl');
const sandbox: Loader = () => import('./labs/sandbox');
const foundations: Loader = () => import('./labs/foundations');
const statlearn: Loader = () => import('./labs/statlearn');
const agents: Loader = () => import('./labs/agents');
const finetune: Loader = () => import('./labs/finetune');
const responsible: Loader = () => import('./labs/responsible');
const vision: Loader = () => import('./labs/vision');
const timeseries: Loader = () => import('./labs/timeseries');
const recsys: Loader = () => import('./labs/recsys');
const graphs: Loader = () => import('./labs/graphs');
const causal: Loader = () => import('./labs/causal');
const datasystems: Loader = () => import('./labs/datasystems');
const compute: Loader = () => import('./labs/compute');
const frontier: Loader = () => import('./labs/frontier');
const theory: Loader = () => import('./labs/theory');
const multimodal: Loader = () => import('./labs/multimodal');
const graphical: Loader = () => import('./labs/graphical');
const reasoning: Loader = () => import('./labs/reasoning');
const safety: Loader = () => import('./labs/safety');

function from(loader: Loader, name: string): LazyExoticComponent<ComponentType<WidgetProps>> {
  return lazy(async () => {
    const mod = await loader();
    return { default: mod[name] as ComponentType<WidgetProps> };
  });
}

export const WIDGETS: Record<string, LazyExoticComponent<ComponentType<WidgetProps>>> = {
  'coin-flips': from(probability, 'CoinFlips'),
  clt: from(probability, 'CLT'),
  bayes: from(probability, 'Bayes'),
  distributions: from(probability, 'Distributions'),
  'gradient-descent': from(math, 'GradientDescentLab'),
  'matrix-transform': from(math, 'MatrixLab'),
  entropy: from(math, 'EntropyLab'),
  'ab-test': from(math, 'ABTestLab'),
  'linear-regression': from(classic, 'LinearRegressionLab'),
  'bias-variance': from(classic, 'BiasVariance'),
  regularization: from(classic, 'RegularizationLab'),
  'logistic-regression': from(classic, 'LogisticLab'),
  knn: from(classic, 'KnnLab'),
  'decision-tree': from(classic, 'TreeLab'),
  'gradient-boosting': from(classic, 'BoostingLab'),
  svm: from(classic, 'SvmLab'),
  kmeans: from(classic, 'KMeansLab'),
  pca: from(classic, 'PcaLab'),
  'nn-playground': from(neural, 'NNPlayground'),
  backprop: from(neural, 'BackpropLab'),
  'vanishing-gradients': from(neural, 'DeepSignalsLab'),
  optimizers: from(neural, 'OptimizerRace'),
  convolution: from(neural, 'ConvolutionLab'),
  tokenizer: from(language, 'TokenizerLab'),
  embeddings: from(language, 'EmbeddingsLab'),
  attention: from(language, 'AttentionLab'),
  sampling: from(language, 'SamplingLab'),
  'beam-search': from(language, 'BeamSearchLab'),
  diffusion: from(language, 'DiffusionLab'),
  'gpu-memory': from(systems, 'GpuMemoryLab'),
  roofline: from(systems, 'RooflineLab'),
  parallelism: from(systems, 'ParallelismLab'),
  quantization: from(systems, 'QuantizationLab'),
  batching: from(systems, 'BatchingLab'),
  'scaling-laws': from(systems, 'ScalingLawsLab'),
  rag: from(systems, 'RagLab'),
  roc: from(evaluation, 'RocLab'),
  leakage: from(evaluation, 'LeakageLab'),
  calibration: from(evaluation, 'CalibrationLab'),
  drift: from(evaluation, 'DriftLab'),
  gridworld: from(rl, 'GridworldLab'),
  bandits: from(rl, 'BanditsLab'),
  'python-sandbox': from(sandbox, 'PythonSandbox'),
  'function-plot': from(foundations, 'FunctionPlotLab'),
  'gaussian-2d': from(foundations, 'Gaussian2DLab'),
  'monte-carlo': from(foundations, 'MonteCarloLab'),
  'multiple-testing': from(foundations, 'MultipleTestingLab'),
  splines: from(statlearn, 'SplinesLab'),
  survival: from(statlearn, 'SurvivalLab'),
  'prompt-injection': from(agents, 'PromptInjectionLab'),
  'agent-loop': from(agents, 'AgentLoopLab'),
  lora: from(finetune, 'LoraLab'),
  fairness: from(responsible, 'FairnessLab'),
  privacy: from(responsible, 'PrivacyLab'),
  detection: from(vision, 'DetectionLab'),
  contrastive: from(vision, 'ContrastiveLab'),
  forecasting: from(timeseries, 'ForecastingLab'),
  'matrix-factorization': from(recsys, 'MatrixFactorizationLab'),
  'message-passing': from(graphs, 'MessagePassingLab'),
  'causal-dag': from(causal, 'CausalDagLab'),
  'tail-latency': from(datasystems, 'TailLatencyLab'),
  'storage-engines': from(datasystems, 'StorageEnginesLab'),
  replication: from(datasystems, 'ReplicationLab'),
  'consistent-hashing': from(datasystems, 'ShardingLab'),
  'stream-windows': from(datasystems, 'StreamWindowsLab'),
  checkpointing: from(compute, 'CheckpointingLab'),
  'tiled-matmul': from(compute, 'TiledMatmulLab'),
  pruning: from(compute, 'PruningLab'),
  'all-reduce': from(compute, 'AllReduceLab'),
  moe: from(frontier, 'MoELab'),
  sae: from(frontier, 'SAELab'),
  dpo: from(frontier, 'DPOLab'),
  speculative: from(frontier, 'SpeculativeLab'),
  convergence: from(theory, 'ConvergenceLab'),
  concentration: from(theory, 'ConcentrationLab'),
  kernels: from(theory, 'KernelsLab'),
  'image-text': from(multimodal, 'ImageTextLab'),
  'bayes-net': from(graphical, 'BayesNetLab'),
  'test-time': from(reasoning, 'TestTimeLab'),
  'ai-control': from(safety, 'ControlLab'),
};

export function WidgetLoading() {
  return (
    <div className="grid h-64 place-items-center text-muted">
      <LoaderCircle className="h-6 w-6 animate-spin" />
    </div>
  );
}

/** Renders a lab by id at full size (Labs page). */
export function LabRenderer({ id, props = {} }: { id: string; props?: Record<string, unknown> }) {
  const Cmp = WIDGETS[id];
  if (!Cmp) return <div className="text-bad-ink">Unknown lab “{id}”.</div>;
  return (
    <WidgetErrorBoundary name={labById[id]?.title ?? id}>
      <Suspense fallback={<WidgetLoading />}>
        <Cmp {...props} />
      </Suspense>
    </WidgetErrorBoundary>
  );
}

/**
 * Event handlers for a lab's container: the lab counts as explored (and earns its XP) on the learner's
 * first real interaction (a tap or click, a slider or input change, a key press), not merely when it
 * appears on screen or is scrolled past.
 */
export function useLabInteraction(id: string | undefined) {
  const visitLab = useProgress((s) => s.visitLab);
  const done = useRef(false);
  useEffect(() => {
    done.current = false;
  }, [id]);
  return useMemo(() => {
    const mark = () => {
      if (done.current || !id || !labById[id]) return;
      done.current = true;
      visitLab(id);
    };
    return {
      onClickCapture: mark,
      onInputCapture: mark,
      onChangeCapture: mark,
      onKeyDownCapture: (e: KeyboardEvent) => {
        if (e.key !== 'Tab' && e.key !== 'Shift') mark();
      },
    };
  }, [id, visitLab]);
}

/** Embeds a lab inside a lesson in compact mode. */
export function WidgetHost({ id, props }: { id: string; props: Record<string, unknown> }) {
  const meta = labById[id];
  const Cmp = WIDGETS[id];
  const interaction = useLabInteraction(id);
  if (!Cmp || !meta) return <div className="my-6 rounded-2xl border border-rose-400/40 p-4 text-sm text-bad-ink">Unknown widget “{id}”.</div>;
  return (
    <section data-am="widget" className="my-8 overflow-hidden rounded-3xl border border-line bg-surface shadow-sm">
      <header className="flex items-center gap-3 border-b border-line bg-surface-2/50 px-5 py-3">
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-brand-gradient text-white">
          <Icon name={meta.icon} className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[11px] font-bold tracking-wider text-brand-ink uppercase">Interactive lab</div>
          <div className="font-display leading-snug font-bold text-ink">{meta.title}</div>
        </div>
        <Link to={`/labs/${id}`} className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-xs font-semibold whitespace-nowrap text-muted hover:bg-surface hover:text-ink">
          Open full lab <ArrowUpRight className="h-3.5 w-3.5" />
        </Link>
      </header>
      <div className="p-5" {...interaction}>
        <WidgetErrorBoundary name={meta.title}>
          <Suspense fallback={<WidgetLoading />}>
            <Cmp {...props} compact />
          </Suspense>
        </WidgetErrorBoundary>
      </div>
    </section>
  );
}
