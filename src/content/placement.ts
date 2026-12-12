/**
 * The placement quiz on the Path page: four bands of three questions, easiest first. The first band
 * where the learner gets fewer than two right decides where they start; "I don't know yet" is always
 * allowed, so nobody has to guess their way into material they haven't met.
 */
import type { Role } from '@/store/progress';

export interface PlacementQuestion {
  id: string;
  prompt: string;
  /** Multiple choice: the first choice is correct (choices are shuffled on screen). */
  choices: string[];
  why: string;
}

export interface PlacementBand {
  id: string;
  title: string;
  /** Where to start if this band isn't passed. */
  startModule: string;
  startBlurb: string;
  questions: PlacementQuestion[];
}

export const PLACEMENT: PlacementBand[] = [
  {
    id: 'zero',
    title: 'Starting from zero',
    startModule: 'il-welcome',
    startBlurb: 'Start at the very beginning: what ML is, then Math from Zero and Python from Zero. Nothing is assumed.',
    questions: [
      { id: 'p-func', prompt: 'If $f(x) = 2x + 1$, what is $f(3)$?', choices: ['7', '6', '9', '5'], why: 'Replace $x$ with 3: $2 \\times 3 + 1 = 7$.' },
      { id: 'p-log', prompt: 'What is $\\log_2 8$?', choices: ['3', '4', '16', '2.08'], why: '$2^3 = 8$, so the base-2 logarithm of 8 is 3.' },
      { id: 'p-len', prompt: 'In Python, what does `len([3, 1, 4])` return?', choices: ['3', '4', '8', '[3, 1, 4]'], why: '`len` counts the items in a list, and this list has three.' },
    ],
  },
  {
    id: 'foundations',
    title: 'Foundations',
    startModule: 'il-python',
    startBlurb: 'Skip the from-zero modules and start the Input Layer with Python & NumPy, then the maths of ML.',
    questions: [
      { id: 'p-dot', prompt: 'What is the dot product of $(1, 2)$ and $(3, 4)$?', choices: ['11', '10', '(3, 8)', '24'], why: '$1 \\times 3 + 2 \\times 4 = 11$.' },
      { id: 'p-deriv', prompt: 'What is the derivative of $x^2$ at $x = 3$?', choices: ['6', '9', '3', '2'], why: 'The derivative of $x^2$ is $2x$, which is 6 at $x = 3$.' },
      { id: 'p-prob', prompt: 'You flip a fair coin twice. What is the probability of two heads?', choices: ['1/4', '1/2', '1/3', '2/4'], why: 'The flips are independent: $\\tfrac12 \\times \\tfrac12 = \\tfrac14$.' },
    ],
  },
  {
    id: 'core-ml',
    title: 'Core machine learning',
    startModule: 'hl-supervised',
    startBlurb: 'Your foundations look solid. Start the Hidden Layers track: supervised learning, honest evaluation and neural networks.',
    questions: [
      { id: 'p-overfit', prompt: 'A model scores 99% on its training data and 70% on held-out data. What is the most likely problem?', choices: ['Overfitting', 'Underfitting', 'The learning rate is too small', 'The held-out set is too large'], why: 'A large gap between training and held-out performance is the classic sign of overfitting.' },
      { id: 'p-precision', prompt: 'Precision answers which question?', choices: ['Of the items the model flagged, how many were really positive?', 'Of the real positives, how many did the model flag?', 'How many predictions were correct overall?', 'How well calibrated are the probabilities?'], why: 'Precision is TP / (TP + FP). The second option describes recall.' },
      { id: 'p-cv', prompt: 'Why do we keep a test set that is never used during model selection?', choices: ['To get an unbiased estimate of performance on new data', 'To make training faster', 'To have more data for the final fit', 'Because cross-validation requires it'], why: 'Any data used to choose models or settings is no longer an honest estimate of performance on unseen data.' },
    ],
  },
  {
    id: 'frontier',
    title: 'Engineering and the frontier',
    startModule: 'fg-framework',
    startBlurb: 'You know the core. Start The Forge, where you build frameworks, LLM apps and production systems, then pick your specialisms.',
    questions: [
      { id: 'p-attn', prompt: 'How does the cost of standard self-attention grow with the sequence length $n$?', choices: ['Quadratically, as $O(n^2)$', 'Linearly, as $O(n)$', 'Logarithmically', 'It does not depend on $n$'], why: 'Every token attends to every other token, so the score matrix has $n^2$ entries.' },
      { id: 'p-kv', prompt: 'During LLM generation, what does the KV cache store?', choices: ['The keys and values of earlier tokens, so they are not recomputed', 'The model weights in compressed form', 'Previous user prompts for retrieval', 'Gradients for the next training step'], why: 'Keys and values of past tokens never change in causal attention, so caching them saves recomputation.' },
      { id: 'p-lora', prompt: 'What does LoRA fine-tuning train?', choices: ['Small low-rank matrices added to frozen weights', 'Every weight in the model at a low learning rate', 'Only the final classification layer', 'A separate reward model'], why: 'LoRA freezes the original weights and learns a low-rank update $BA$ for selected matrices.' },
    ],
  },
];

/** Where to go when every band is passed, by target role. */
export const ADVANCED_START: Record<Role, { module: string; blurb: string }> = {
  'ml-engineer': { module: 'fg-production', blurb: 'You are past the core. Go straight to production ML systems, then specialise in Attention Heads.' },
  'ai-engineer': { module: 'fg-ai-engineering', blurb: 'You are past the core. Go straight to AI Engineering in Depth and Agentic Systems.' },
  infra: { module: 'cg-data-systems', blurb: 'You are past the core. Start the Compute Graph track: data systems, GPUs and distributed training.' },
  researcher: { module: 'ls-modern-llms', blurb: 'You are past the core. Head for the research frontier in Latent Space, then the Backward Pass.' },
  'data-scientist': { module: 'hl-stat-learning', blurb: 'You are past the core. Deepen your statistics, then causal inference in Attention Heads.' },
  curious: { module: 'ls-modern-llms', blurb: 'You are past the core. Explore the frontier in Latent Space, or pick a specialism in Attention Heads.' },
};

/** Index of the first band with fewer than two right answers (PLACEMENT.length if all are passed). */
export function placementBand(correctByBand: number[]): number {
  const i = correctByBand.findIndex((c) => c < 2);
  return i < 0 ? PLACEMENT.length : i;
}
