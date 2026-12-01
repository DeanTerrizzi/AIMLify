import type { ModuleMeta, TrackMeta } from './types';

/**
 * The curriculum skeleton. Lessons live in src/content/lessons/<track>/<module>/NN-slug.md
 * and are ordered by file name. To add a module, add it here and create its folder.
 *
 * The tracks follow a forward pass through a neural network: you enter at the Input Layer,
 * learn in the Hidden Layers, build in The Forge, explore Latent Space, and the job is the Output Layer.
 */
export const CURRICULUM: Array<TrackMeta & { modules: ModuleMeta[] }> = [
  {
    id: 'input-layer',
    title: 'Input Layer',
    level: 'Beginner',
    tagline: 'Build the foundations',
    description: 'Python and NumPy, the math of machine learning, probability, statistics and the engineering habits every ML engineer needs.',
    icon: 'Sprout',
    theme: {
      gradient: 'from-emerald-400 to-teal-500',
      text: 'text-emerald-600 dark:text-emerald-400',
      soft: 'bg-emerald-500/10',
      ring: 'ring-emerald-400/40',
      dot: 'bg-emerald-400',
      hex: '#34d399',
    },
    modules: [
      { id: 'il-welcome', title: 'Welcome to AI & ML', description: 'What ML and AI engineers actually do, how a model learns, and a map of the field.', icon: 'Compass' },
      { id: 'il-python', title: 'Python & NumPy for ML', description: 'Vectorised NumPy, pandas, plotting and your first model from scratch, run right here.', icon: 'Code' },
      { id: 'il-linear-algebra', title: 'Linear Algebra for ML', description: 'Vectors, matrices, projections, eigenvectors and the SVD, the way models use them.', icon: 'Grid3x3' },
      { id: 'il-calculus', title: 'Calculus & Optimization', description: 'Derivatives, gradients, the chain rule and gradient descent: how every model learns.', icon: 'TrendingDown' },
      { id: 'il-probability', title: 'Probability & Information', description: 'Distributions, Bayes, maximum likelihood, entropy and cross-entropy.', icon: 'Dices' },
      { id: 'il-statistics', title: 'Statistics & Experiments', description: 'Estimation, confidence intervals, hypothesis tests, the bootstrap and A/B tests.', icon: 'ChartColumn' },
      { id: 'il-toolkit', title: 'The Engineer’s Toolkit', description: 'pandas, SQL, Git, testing and reproducibility: the habits that make ML work trustworthy.', icon: 'Wrench' },
    ],
  },
  {
    id: 'hidden-layers',
    title: 'Hidden Layers',
    level: 'Intermediate',
    tagline: 'Learn from data',
    description: 'Supervised and unsupervised learning, honest evaluation, trees and ensembles, and neural networks built from scratch.',
    icon: 'Layers',
    theme: {
      gradient: 'from-sky-400 to-indigo-500',
      text: 'text-sky-600 dark:text-sky-400',
      soft: 'bg-sky-500/10',
      ring: 'ring-sky-400/40',
      dot: 'bg-sky-400',
      hex: '#38bdf8',
    },
    modules: [
      { id: 'hl-supervised', title: 'Supervised Learning', description: 'Linear and logistic regression, loss functions, regularisation and the bias–variance trade-off.', icon: 'Target' },
      { id: 'hl-evaluation', title: 'Evaluating Models Honestly', description: 'Metrics, cross-validation, leakage, imbalanced data, calibration and error analysis.', icon: 'ShieldCheck' },
      { id: 'hl-classic', title: 'Trees, Ensembles & Classic ML', description: 'k-NN, SVMs, decision trees, random forests and gradient boosting: the workhorses of tabular data.', icon: 'TreePine' },
      { id: 'hl-unsupervised', title: 'Unsupervised Learning', description: 'Clustering, mixture models, PCA and visualising high-dimensional data: finding structure without labels.', icon: 'Shapes' },
      { id: 'hl-neural-nets', title: 'Neural Networks from Scratch', description: 'Perceptrons, backpropagation, initialisation, normalisation and optimisers, built by hand.', icon: 'Network' },
      { id: 'hl-deep-learning', title: 'Deep Learning Architectures', description: 'CNNs, RNNs, embeddings, attention and transfer learning: the building blocks of modern models.', icon: 'Brain' },
    ],
  },
  {
    id: 'the-forge',
    title: 'The Forge',
    level: 'Engineering',
    tagline: 'Build and ship AI systems',
    description: 'Build your own PyTorch, then LLM apps, data pipelines, training at scale, fast inference, MLOps and ML system design: the craft of the ML engineer.',
    icon: 'Hammer',
    theme: {
      gradient: 'from-orange-400 to-rose-500',
      text: 'text-orange-600 dark:text-orange-400',
      soft: 'bg-orange-500/10',
      ring: 'ring-orange-400/40',
      dot: 'bg-orange-400',
      hex: '#fb923c',
    },
    modules: [
      { id: 'fg-framework', title: 'Build Your Own PyTorch', description: 'Tensors, autograd, modules, optimisers and training loops, written by you and mapped to the real PyTorch.', icon: 'Blocks' },
      { id: 'fg-llm-apps', title: 'LLM Engineering', description: 'Prompting, structured output, tool use, RAG, agents and evals: reliable products on top of language models.', icon: 'MessagesSquare' },
      { id: 'fg-data', title: 'Data & Features for ML', description: 'Pipelines, data quality, labelling, feature stores, embeddings and vector search.', icon: 'Database' },
      { id: 'fg-training', title: 'Training at Scale', description: 'GPUs, mixed precision, memory budgets, and data, tensor and pipeline parallelism.', icon: 'Cpu' },
      { id: 'fg-inference', title: 'Inference & Serving', description: 'Batching, the KV cache, quantisation, distillation and speculative decoding: fast, cheap serving.', icon: 'Zap' },
      { id: 'fg-mlops', title: 'MLOps & Production', description: 'Deployment, monitoring, drift, online experiments and CI/CD for models that live in production.', icon: 'Server' },
      { id: 'fg-system-design', title: 'ML System Design', description: 'Recommenders, search, ranking and fraud: designing end-to-end ML systems the way interviews ask.', icon: 'Workflow' },
    ],
  },
  {
    id: 'latent-space',
    title: 'Latent Space',
    level: 'Advanced',
    tagline: 'The research frontier',
    description: 'Learning theory, probabilistic ML, transformers in depth, generative models, reinforcement learning, post-training, interpretability and research rigor: PhD territory.',
    icon: 'Telescope',
    theme: {
      gradient: 'from-violet-500 to-fuchsia-600',
      text: 'text-violet-600 dark:text-violet-400',
      soft: 'bg-violet-500/10',
      ring: 'ring-violet-400/40',
      dot: 'bg-violet-400',
      hex: '#a78bfa',
    },
    modules: [
      { id: 'ls-theory', title: 'Learning Theory', description: 'Generalisation bounds, VC dimension, double descent and why huge networks still generalise.', icon: 'Sigma' },
      { id: 'ls-probabilistic', title: 'Probabilistic & Bayesian ML', description: 'Bayesian inference, variational methods, MCMC, Gaussian processes and graphical models.', icon: 'Waves' },
      { id: 'ls-transformers', title: 'Transformers & LLMs in Depth', description: 'Attention maths, positional encodings, scaling laws, mixture-of-experts and long context.', icon: 'Atom' },
      { id: 'ls-generative', title: 'Generative Models', description: 'Autoencoders, VAEs, GANs, normalising flows, diffusion and flow matching.', icon: 'Palette' },
      { id: 'ls-rl', title: 'Reinforcement Learning', description: 'MDPs, dynamic programming, Q-learning, policy gradients, PPO and bandits.', icon: 'Gamepad2' },
      { id: 'ls-post-training', title: 'Post-training & Alignment', description: 'Instruction tuning, RLHF, DPO, reinforcement learning for reasoning, and safety evaluation.', icon: 'Scale' },
      { id: 'ls-interpretability', title: 'Interpretability & Robustness', description: 'Attribution, probes, sparse autoencoders, adversarial examples, distribution shift and calibration.', icon: 'Microscope' },
      { id: 'ls-research', title: 'Research Rigor', description: 'Reading and reproducing papers, ablations, the statistics of ML results and benchmark pitfalls.', icon: 'FlaskConical' },
    ],
  },
  {
    id: 'output-layer',
    title: 'Output Layer',
    level: 'Career',
    tagline: 'Land the job',
    description: 'Roles, companies, hiring paths, every interview round, portfolio projects and a study plan.',
    icon: 'Briefcase',
    theme: {
      gradient: 'from-amber-400 to-orange-500',
      text: 'text-amber-600 dark:text-amber-400',
      soft: 'bg-amber-500/10',
      ring: 'ring-amber-400/40',
      dot: 'bg-amber-400',
      hex: '#fbbf24',
    },
    modules: [
      { id: 'ol-breaking-in', title: 'Breaking Into AI & ML', description: 'The roles, the companies, the education question and how hiring actually works.', icon: 'Map' },
      { id: 'ol-interviews', title: 'Interview Mastery', description: 'Coding, ML breadth, system design, LLM rounds, research talks and behavioural interviews.', icon: 'Trophy' },
      { id: 'ol-edge', title: 'Build Your Edge', description: 'Portfolio projects, open source, competitions, a resume that gets read and a study plan.', icon: 'Rocket' },
    ],
  },
];

export interface ProblemTopic {
  id: string;
  title: string;
  icon: string;
  description: string;
}

export const PROBLEM_TOPICS: ProblemTopic[] = [
  { id: 'probability', title: 'Probability & Statistics', icon: 'Dices', description: 'Probability puzzles, Bayes and statistics questions from data-science and research interviews.' },
  { id: 'math', title: 'Linear Algebra & Calculus', icon: 'Sigma', description: 'Matrices, gradients and optimisation: the math behind every model.' },
  { id: 'ml-fundamentals', title: 'ML Fundamentals', icon: 'Brain', description: 'Bias–variance, regularisation, loss functions and the classic algorithms.' },
  { id: 'evaluation', title: 'Metrics & Evaluation', icon: 'ShieldCheck', description: 'Choosing metrics, validating honestly and spotting leakage.' },
  { id: 'deep-learning', title: 'Deep Learning', icon: 'Network', description: 'Backpropagation, architectures, initialisation, normalisation and training dynamics.' },
  { id: 'llms', title: 'Transformers & LLMs', icon: 'MessagesSquare', description: 'Attention, tokenisation, decoding, scaling and fine-tuning.' },
  { id: 'ai-engineering', title: 'LLM Apps & Agents', icon: 'Bot', description: 'RAG, agents, tool use, evals and guardrails.' },
  { id: 'generative', title: 'Generative Models', icon: 'Palette', description: 'Autoencoders, VAEs, GANs, diffusion and decoding strategies.' },
  { id: 'rl', title: 'Reinforcement Learning', icon: 'Gamepad2', description: 'MDPs, Q-learning, policy gradients and bandits.' },
  { id: 'system-design', title: 'ML System Design', icon: 'Workflow', description: 'Design recommenders, search, ranking and fraud systems end to end.' },
  { id: 'napkin', title: 'Napkin Math', icon: 'NotebookPen', description: 'Estimate memory, compute, latency and cost on the back of an envelope.' },
  { id: 'coding', title: 'ML Coding Challenges', icon: 'Code', description: 'Implement ML algorithms from scratch in Python, checked by hidden tests.' },
  { id: 'algorithms', title: 'Algorithms & Data Structures', icon: 'Binary', description: 'The classic coding-interview questions that ML engineers still face.' },
  { id: 'data', title: 'Data, SQL & Experiments', icon: 'Database', description: 'pandas, SQL, data cleaning and A/B testing.' },
  { id: 'mlops', title: 'MLOps & Production', icon: 'Server', description: 'Deployment, monitoring, drift and reliability.' },
];

/** Modules emphasised for each target role (used for personalised recommendations). */
export const ROLE_FOCUS: Record<string, { label: string; blurb: string; modules: string[]; topics: string[] }> = {
  'ml-engineer': {
    label: 'ML Engineer',
    blurb: 'Solid ML fundamentals, honest evaluation, deep learning and production engineering are what ML-engineering interviews test.',
    modules: ['hl-supervised', 'hl-evaluation', 'hl-neural-nets', 'fg-framework', 'fg-data', 'fg-mlops', 'fg-system-design'],
    topics: ['coding', 'ml-fundamentals', 'system-design', 'evaluation'],
  },
  'ai-engineer': {
    label: 'AI Engineer',
    blurb: 'You build products on top of large models: prompting, RAG, agents, evals and serving costs are your daily work.',
    modules: ['hl-deep-learning', 'fg-llm-apps', 'fg-inference', 'fg-mlops', 'ls-transformers', 'ls-post-training'],
    topics: ['ai-engineering', 'llms', 'evaluation'],
  },
  infra: {
    label: 'ML Infrastructure Engineer',
    blurb: 'GPUs, distributed training, fast inference and the systems that keep models running set great infrastructure engineers apart.',
    modules: ['il-toolkit', 'fg-framework', 'fg-training', 'fg-inference', 'fg-mlops', 'ls-transformers'],
    topics: ['napkin', 'algorithms', 'mlops', 'llms'],
  },
  researcher: {
    label: 'Research Scientist',
    blurb: 'Deep math, learning theory, modern architectures and rigorous experiments are the core of research roles.',
    modules: ['il-linear-algebra', 'il-probability', 'ls-theory', 'ls-transformers', 'ls-generative', 'ls-rl', 'ls-research'],
    topics: ['math', 'deep-learning', 'generative', 'rl'],
  },
  'data-scientist': {
    label: 'Data Scientist',
    blurb: 'Statistics, experiments, classic ML and clear communication win data-science interviews.',
    modules: ['il-statistics', 'il-toolkit', 'hl-supervised', 'hl-evaluation', 'hl-classic', 'hl-unsupervised'],
    topics: ['probability', 'data', 'evaluation', 'ml-fundamentals'],
  },
  curious: {
    label: 'Curious Explorer',
    blurb: 'Follow the tracks in order: each builds on the last.',
    modules: ['il-welcome', 'il-python', 'il-calculus', 'hl-supervised', 'hl-neural-nets'],
    topics: ['ml-fundamentals', 'probability', 'napkin'],
  },
};
