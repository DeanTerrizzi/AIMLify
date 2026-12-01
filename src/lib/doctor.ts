/**
 * Training Run Doctor: procedurally generated "sick" training runs. Each case has loss curves, a short
 * case note, four candidate diagnoses (one right) and the fix. Curves are synthetic but shaped like the
 * real failure modes, so the skill being practised (reading curves) transfers.
 */
import { Random } from './random';

export type DiagnosisId =
  | 'lr-high'
  | 'lr-low'
  | 'overfitting'
  | 'underfitting'
  | 'leakage'
  | 'broken-labels'
  | 'exploding'
  | 'distribution-shift'
  | 'no-shuffle'
  | 'eval-mode';

export interface Diagnosis {
  id: DiagnosisId;
  label: string;
  fix: string;
  why: string;
}

export const DIAGNOSES: Record<DiagnosisId, Diagnosis> = {
  'lr-high': {
    id: 'lr-high',
    label: 'Learning rate too high',
    why: 'Each update overshoots the minimum, so the loss bounces around and eventually diverges to inf or NaN.',
    fix: 'Cut the learning rate by about 10×, add warmup, and clip gradients. A learning-rate range test finds a safe value quickly.',
  },
  'lr-low': {
    id: 'lr-low',
    label: 'Learning rate too low',
    why: 'Updates are tiny: the loss falls in an almost straight line and would need far more steps to converge.',
    fix: 'Raise the learning rate (try 3× steps up), or run a learning-rate range test and pick the steepest descent point.',
  },
  overfitting: {
    id: 'overfitting',
    label: 'Overfitting',
    why: 'Training loss keeps falling while validation loss turns upward: the model is memorising the training set.',
    fix: 'Stop early at the validation minimum, add regularisation (weight decay, dropout, augmentation), or get more data.',
  },
  underfitting: {
    id: 'underfitting',
    label: 'Underfitting: the model is too simple',
    why: 'Train and validation losses flatten out together at a high value. The model lacks the capacity (or features) to fit even the training data.',
    fix: 'Use a bigger model or better features, train longer, and reduce regularisation.',
  },
  leakage: {
    id: 'leakage',
    label: 'Leakage between train and validation',
    why: 'Validation looks better than training and too good to be true: the validation set shares examples or target information with training.',
    fix: 'Deduplicate across splits, split by entity or time instead of by row, and audit features that encode the label.',
  },
  'broken-labels': {
    id: 'broken-labels',
    label: 'Labels don’t match inputs (pipeline bug)',
    why: 'Loss sticks at chance level, ln(number of classes), because nothing in the inputs predicts the labels.',
    fix: 'Check that labels are paired with the right inputs (look at a batch!), then confirm the model can overfit one small batch.',
  },
  exploding: {
    id: 'exploding',
    label: 'Exploding gradients',
    why: 'Training is mostly fine but hit by sudden huge spikes, when a single bad gradient step throws the weights far off.',
    fix: 'Clip the gradient norm (e.g. to 1.0), lower the learning rate, and use normalisation layers and careful initialisation.',
  },
  'distribution-shift': {
    id: 'distribution-shift',
    label: 'Validation data comes from a different distribution',
    why: 'There is a large, constant gap from the very first epoch, and validation never improves past a plateau. That points to different data, not overfitting.',
    fix: 'Make validation look like production data (same sources, time period and preprocessing) and train on more representative data.',
  },
  'no-shuffle': {
    id: 'no-shuffle',
    label: 'Training data isn’t shuffled',
    why: 'The loss repeats the same saw-tooth every epoch: batches arrive sorted (for example by class), so the model swings towards whatever it saw last.',
    fix: 'Shuffle the dataset every epoch (shuffle=True in the DataLoader), or interleave the sources.',
  },
  'eval-mode': {
    id: 'eval-mode',
    label: 'Validation runs in training mode',
    why: 'Validation loss is noisy and inconsistent while training is smooth. Dropout and batch-norm are still in training mode during evaluation.',
    fix: 'Call model.eval() (and use torch.no_grad()) before validating, and model.train() afterwards.',
  },
};

export interface DoctorCase {
  diagnosis: DiagnosisId;
  context: string;
  note: string;
  xLabel: string;
  yLabel: string;
  steps: number[];
  train: number[];
  /** Validation curve, when the case has one. */
  val?: number[];
  /** Step at which the run crashed (NaN), if it did. */
  crashedAt?: number;
  options: DiagnosisId[];
}

const N = 80;
const decay = (t: number, start: number, end: number, tau: number) => end + (start - end) * Math.exp(-t / tau);

interface Built {
  note: string;
  train: number[];
  val?: number[];
  crashedAt?: number;
}

const CONTEXTS = [
  { context: 'Image classifier (10 classes)', classes: 10 },
  { context: 'Sentiment model on product reviews (3 classes)', classes: 3 },
  { context: 'Churn model on customer tables (2 classes)', classes: 2 },
  { context: 'Small language model (character level, 65 symbols)', classes: 65 },
];

function noise(r: Random, scale: number) {
  return r.normal(0, scale);
}

const BUILDERS: Record<DiagnosisId, (r: Random, chance: number) => Built> = {
  'lr-high': (r, chance) => {
    const crash = r.int(22, 45);
    const train: number[] = [];
    for (let t = 0; t <= N; t++) {
      if (t > crash) break;
      const wobble = (1 + (2.2 * t) / crash) * 0.18 * chance;
      train.push(Math.max(0.05, chance * 0.95 + Math.abs(noise(r, wobble)) * (t % 3 === 0 ? 1.8 : 1)));
    }
    train[train.length - 1] = chance * 3;
    return { note: `The loss never settles: it jumps around from the start and the run stops with NaN at step ${crash}.`, train, crashedAt: crash };
  },
  'lr-low': (r, chance) => {
    const train = Array.from({ length: N + 1 }, (_, t) => chance - chance * 0.22 * (t / N) + noise(r, 0.008 * chance));
    const val = train.map((v) => v + 0.02 * chance + noise(r, 0.008 * chance));
    return { note: 'Both curves fall slowly and steadily, in an almost straight line. After 80 epochs the loss has barely moved from where it started.', train, val };
  },
  overfitting: (r, chance) => {
    const turn = r.int(15, 30);
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.04 * chance, 14) + Math.abs(noise(r, 0.01 * chance)));
    const val = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.38 * chance, 9) + 0.0009 * chance * Math.max(0, t - turn) ** 1.5 + noise(r, 0.015 * chance));
    return { note: `Training loss keeps dropping towards zero, but validation loss bottoms out around epoch ${turn} and climbs after that.`, train, val };
  },
  underfitting: (r, chance) => {
    const floor = r.uniform(0.55, 0.7) * chance;
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, floor, 8) + noise(r, 0.01 * chance));
    const val = train.map((v) => v + 0.03 * chance + noise(r, 0.01 * chance));
    return { note: 'Both losses flatten early, side by side, at a high value. More epochs change nothing. The model is a small two-layer network.', train, val };
  },
  leakage: (r, chance) => {
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.35 * chance, 12) + noise(r, 0.012 * chance));
    const val = Array.from({ length: N + 1 }, (_, t) => decay(t, chance * 0.6, 0.03 * chance, 6) + Math.abs(noise(r, 0.006 * chance)));
    return { note: 'Validation loss is far below training loss from the first epoch, and validation accuracy hits 99.6%. In production the model is barely better than a coin flip.', train, val };
  },
  'broken-labels': (r, chance) => {
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance * 1.15, chance, 4) + noise(r, 0.006 * chance));
    const val = Array.from({ length: N + 1 }, () => chance + noise(r, 0.008 * chance));
    return { note: `Loss drops a little in the first steps, then sits at ${chance.toFixed(2)} forever, which is exactly ln(number of classes). Even a single small batch can't be memorised.`, train, val };
  },
  exploding: (r, chance) => {
    const spikes = new Set([r.int(15, 25), r.int(38, 50), r.int(60, 72)]);
    let bump = 0;
    const train = Array.from({ length: N + 1 }, (_, t) => {
      if (spikes.has(t)) bump = chance * r.uniform(1.4, 2.4);
      bump *= 0.55;
      return decay(t, chance, 0.25 * chance, 12) + bump + Math.abs(noise(r, 0.012 * chance));
    });
    return { note: 'An LSTM on long sequences. The loss is falling nicely, then jumps sharply every so often, and the logged gradient norm reaches 10⁴ at those steps.', train };
  },
  'distribution-shift': (r, chance) => {
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.12 * chance, 10) + noise(r, 0.01 * chance));
    const plateau = r.uniform(0.62, 0.75) * chance;
    const val = Array.from({ length: N + 1 }, (_, t) => decay(t, chance * 1.05, plateau, 6) + noise(r, 0.012 * chance));
    return { note: 'Training data is from 2023; the validation set was collected this month from a new app version. The gap is wide from epoch 3 onward, and validation never rises. It just stays flat.', train, val };
  },
  'no-shuffle': (r, chance) => {
    const period = 10;
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.3 * chance, 18) + 0.35 * chance * ((t % period) / period) + noise(r, 0.008 * chance));
    return { note: 'The training loss has a regular saw-tooth: within every epoch it climbs steadily, then drops at the start of the next. The dataset is stored sorted by class.', train };
  },
  'eval-mode': (r, chance) => {
    const train = Array.from({ length: N + 1 }, (_, t) => decay(t, chance, 0.25 * chance, 12) + noise(r, 0.006 * chance));
    const val = train.map((v) => v + 0.1 * chance + Math.abs(noise(r, 0.12 * chance)));
    return { note: 'The model uses dropout and batch-norm. Training loss is smooth, but validation loss zig-zags, and evaluating the same checkpoint twice gives different numbers.', train, val };
  },
};

const ALL: DiagnosisId[] = Object.keys(DIAGNOSES) as DiagnosisId[];

export function makeCase(r: Random, diagnosis: DiagnosisId): DoctorCase {
  const ctx = r.choice(CONTEXTS);
  const chance = Math.log(ctx.classes);
  const built = BUILDERS[diagnosis](r, chance);
  const distractors = r.shuffle(ALL.filter((d) => d !== diagnosis)).slice(0, 3);
  return {
    diagnosis,
    context: ctx.context,
    note: built.note,
    xLabel: diagnosis === 'lr-high' || diagnosis === 'exploding' ? 'Step (×100)' : 'Epoch',
    yLabel: 'Loss',
    steps: built.train.map((_, i) => i),
    train: built.train,
    val: built.val,
    crashedAt: built.crashedAt,
    options: r.shuffle([diagnosis, ...distractors]),
  };
}

/** A shift of `count` cases with distinct diagnoses (repeats only once every diagnosis has appeared). */
export function makeShift(r: Random, count: number): DoctorCase[] {
  const order: DiagnosisId[] = [];
  while (order.length < count) order.push(...r.shuffle(ALL));
  return order.slice(0, count).map((d) => makeCase(r, d));
}
