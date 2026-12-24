/**
 * "Go deeper" reading for each module: books (by chapter), papers, free courses and sites. These are
 * pointers to where to read more, never copies: AIMLify's lessons are written in its own words.
 * Free online resources carry a URL; books are cited by author, title and chapter.
 */

export type ReadingKind = 'book' | 'paper' | 'course' | 'site';

export interface Reading {
  title: string;
  by: string;
  kind: ReadingKind;
  /** Which part to read: chapters, sections or lectures. */
  where?: string;
  /** Present for resources that are free online. */
  url?: string;
}

/* Books used across many modules (author lists shortened for space). */
const GERON = { title: 'Hands-On Machine Learning with Scikit-Learn and PyTorch', by: 'Aurélien Géron (O’Reilly, 2026)', kind: 'book' } as const;
const ISLP = { title: 'An Introduction to Statistical Learning, with Applications in Python', by: 'James, Witten, Hastie, Tibshirani & Taylor (2023)', kind: 'book', url: 'https://www.statlearning.com/' } as const;
const DMLS = { title: 'Designing Machine Learning Systems', by: 'Chip Huyen (O’Reilly, 2022)', kind: 'book' } as const;
const AIE = { title: 'AI Engineering: Building Applications with Foundation Models', by: 'Chip Huyen (O’Reilly, 2025)', kind: 'book' } as const;
const DDIA = { title: 'Designing Data-Intensive Applications, 2nd edition', by: 'Martin Kleppmann & Chris Riccomini (O’Reilly, 2026)', kind: 'book' } as const;
const LLM_SCRATCH = { title: 'Build a Large Language Model (From Scratch)', by: 'Sebastian Raschka (Manning, 2025)', kind: 'book' } as const;
const MLSYS = { title: 'Machine Learning Systems', by: 'Vijay Janapa Reddi et al. (MIT Press; free at mlsysbook.ai)', kind: 'book', url: 'https://mlsysbook.ai/' } as const;
const D2L = { title: 'Dive into Deep Learning', by: 'Zhang, Lipton, Li & Smola (free online)', kind: 'book', url: 'https://d2l.ai/' } as const;
const DLBOOK = { title: 'Deep Learning', by: 'Goodfellow, Bengio & Courville (MIT Press; free online)', kind: 'book', url: 'https://www.deeplearningbook.org/' } as const;
const UDL = { title: 'Understanding Deep Learning', by: 'Simon J. D. Prince (MIT Press, 2023; free online)', kind: 'book', url: 'https://udlbook.github.io/udlbook/' } as const;
const MML = { title: 'Mathematics for Machine Learning', by: 'Deisenroth, Faisal & Ong (free online)', kind: 'book', url: 'https://mml-book.github.io/' } as const;
const PML = { title: 'Probabilistic Machine Learning (Books 1 and 2)', by: 'Kevin P. Murphy (MIT Press; free drafts online)', kind: 'book', url: 'https://probml.github.io/pml-book/' } as const;
const ESL = { title: 'The Elements of Statistical Learning', by: 'Hastie, Tibshirani & Friedman (free online)', kind: 'book', url: 'https://hastie.su.domains/ElemStatLearn/' } as const;
const SUTTON = { title: 'Reinforcement Learning: An Introduction', by: 'Sutton & Barto (free online)', kind: 'book', url: 'http://incompleteideas.net/book/the-book-2nd.html' } as const;
const UML = { title: 'Understanding Machine Learning: From Theory to Algorithms', by: 'Shalev-Shwartz & Ben-David (free online)', kind: 'book', url: 'https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/' } as const;
const BOYD = { title: 'Convex Optimization', by: 'Boyd & Vandenberghe (free online)', kind: 'book', url: 'https://web.stanford.edu/~boyd/cvxbook/' } as const;
const CAUSAL_MIXTAPE = { title: 'Causal Inference: The Mixtape', by: 'Scott Cunningham (free online)', kind: 'book', url: 'https://mixtape.scunning.com/' } as const;
const WHATIF = { title: 'Causal Inference: What If', by: 'Hernán & Robins (free online)', kind: 'book', url: 'https://miguelhernan.org/whatifbook' } as const;
const CS336 = { title: 'CS336: Language Modeling from Scratch', by: 'Stanford (free lectures)', kind: 'course', url: 'https://cs336.stanford.edu/' } as const;
const CS229 = { title: 'CS229: Machine Learning', by: 'Stanford (free lecture notes)', kind: 'course', url: 'https://cs229.stanford.edu/' } as const;
const CS231N = { title: 'CS231n: Deep Learning for Computer Vision', by: 'Stanford (free notes)', kind: 'course', url: 'https://cs231n.github.io/' } as const;
const CS224N = { title: 'CS224n: Natural Language Processing with Deep Learning', by: 'Stanford (free lectures)', kind: 'course', url: 'https://web.stanford.edu/class/cs224n/' } as const;
const DLSYS = { title: 'Deep Learning Systems (10-414/714)', by: 'Carnegie Mellon University (free lectures)', kind: 'course', url: 'https://dlsyscourse.org/' } as const;
const EFFICIENTML = { title: 'TinyML and Efficient Deep Learning (6.5940)', by: 'MIT, Song Han (free lectures)', kind: 'course', url: 'https://efficientml.ai/' } as const;
const SPINNINGUP = { title: 'Spinning Up in Deep RL', by: 'OpenAI (free online)', kind: 'site', url: 'https://spinningup.openai.com/' } as const;
const SCALING_BOOK = { title: 'How to Scale Your Model', by: 'Austin et al., Google DeepMind (free online)', kind: 'book', url: 'https://jax-ml.github.io/scaling-book/' } as const;

export const READINGS: Record<string, Reading[]> = {
  /* ------------------------------ Input Layer ------------------------------ */
  'il-welcome': [
    { ...GERON, where: 'Chapter 1, The Machine Learning Landscape' },
    { ...DMLS, where: 'Chapter 1, Overview of Machine Learning Systems' },
    { ...AIE, where: 'Chapter 1, Introduction to Building AI Applications with Foundation Models' },
  ],
  'il-math-zero': [
    { title: 'Algebra 1', by: 'Khan Academy (free course)', kind: 'course', url: 'https://www.khanacademy.org/math/algebra', where: 'Linear equations, functions and graphs, slope' },
    { title: 'Algebra 2', by: 'Khan Academy (free course)', kind: 'course', url: 'https://www.khanacademy.org/math/algebra2', where: 'Exponential models and logarithms' },
    { title: 'An Intuitive Guide to Exponential Functions & e', by: 'Kalid Azad, BetterExplained (free)', kind: 'site', url: 'https://betterexplained.com/articles/an-intuitive-guide-to-exponential-functions-e/' },
  ],
  'il-python-zero': [
    { title: 'Python for Everybody', by: 'Charles Severance (free book and videos)', kind: 'course', url: 'https://www.py4e.com/' },
    { title: 'Think Python, 3rd edition', by: 'Allen B. Downey (free online)', kind: 'book', url: 'https://allendowney.github.io/ThinkPython/' },
    { title: 'The Python Tutorial', by: 'Python Software Foundation (free)', kind: 'site', url: 'https://docs.python.org/3/tutorial/' },
  ],
  'il-python': [
    { ...GERON, where: 'Chapter 2, End-to-End Machine Learning Project' },
    { ...ISLP, where: 'Section 2.3, Lab: Introduction to Python' },
    { title: 'Python for Data Analysis, 3rd edition', by: 'Wes McKinney (free online)', kind: 'book', url: 'https://wesmckinney.com/book/' },
  ],
  'il-linear-algebra': [
    { ...MML, where: 'Chapters 2–4: linear algebra, analytic geometry, matrix decompositions' },
    { title: 'Essence of Linear Algebra', by: '3Blue1Brown (free videos)', kind: 'course', url: 'https://www.3blue1brown.com/topics/linear-algebra' },
    { title: 'Linear Algebra (18.06)', by: 'MIT, Gilbert Strang (free lectures)', kind: 'course', url: 'https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/' },
  ],
  'il-calculus': [
    { ...MML, where: 'Chapters 5 and 7: vector calculus, continuous optimisation' },
    { ...GERON, where: 'Appendix A, Autodiff' },
    { title: 'Essence of Calculus', by: '3Blue1Brown (free videos)', kind: 'course', url: 'https://www.3blue1brown.com/topics/calculus' },
  ],
  'il-probability': [
    { ...MML, where: 'Chapter 6, Probability and Distributions' },
    { title: 'Introduction to Probability', by: 'Blitzstein & Hwang (free online)', kind: 'book', url: 'https://projects.iq.harvard.edu/stat110' },
    { ...PML, where: 'Book 1, Chapters 2–3' },
  ],
  'il-statistics': [
    { ...ISLP, where: 'Chapter 5 (resampling), Chapter 13 (multiple testing)' },
    { title: 'Trustworthy Online Controlled Experiments', by: 'Kohavi, Tang & Xu (Cambridge, 2020)', kind: 'book' },
    { title: 'All of Statistics', by: 'Larry Wasserman (Springer, 2004)', kind: 'book' },
  ],
  'il-toolkit': [
    { title: 'The Missing Semester of Your CS Education', by: 'MIT (free lectures)', kind: 'course', url: 'https://missing.csail.mit.edu/' },
    { ...DMLS, where: 'Chapter 3, Data Engineering Fundamentals' },
    { ...DDIA, where: 'Chapter 5, Encoding and Evolution' },
  ],

  /* ----------------------------- Hidden Layers ----------------------------- */
  'hl-supervised': [
    { ...ISLP, where: 'Chapters 3–4 and 6: linear regression, classification, regularisation' },
    { ...GERON, where: 'Chapter 4, Training Models' },
    { ...CS229, where: 'Lecture notes on linear models and generalised linear models' },
  ],
  'hl-evaluation': [
    { ...GERON, where: 'Chapter 3, Classification (performance measures)' },
    { ...ISLP, where: 'Chapter 5, Resampling Methods' },
    { ...DMLS, where: 'Chapter 6, Model Offline Evaluation' },
  ],
  'hl-classic': [
    { ...ISLP, where: 'Chapters 8–9: tree-based methods, support vector machines' },
    { ...GERON, where: 'Chapters 5–6: decision trees, ensembles and random forests' },
    { ...ESL, where: 'Chapters 9–10 and 15: trees, boosting, random forests' },
  ],
  'hl-ml-project': [
    { ...GERON, where: 'Chapter 2, End-to-End Machine Learning Project' },
    { ...DMLS, where: 'Chapters 2 and 4–6: framing problems, training data, feature engineering, model development' },
    { title: 'Rules of Machine Learning', by: 'Martin Zinkevich, Google (free)', kind: 'site', url: 'https://developers.google.com/machine-learning/guides/rules-of-ml' },
    { title: 'Deep Learning Tuning Playbook', by: 'Google Research (free)', kind: 'site', url: 'https://github.com/google-research/tuning_playbook' },
  ],
  'hl-unsupervised': [
    { ...ISLP, where: 'Chapter 12, Unsupervised Learning' },
    { ...GERON, where: 'Chapters 7–8: dimensionality reduction, unsupervised learning' },
  ],
  'hl-stat-learning': [
    { ...ISLP, where: 'Sections 4.4–4.6 (generative classifiers, GLMs), Chapters 6–7 (shrinkage, splines, GAMs), Chapter 11 (survival) and Section 12.3 (missing values)' },
    { ...ESL, where: 'Chapters 3–5 and 9: shrinkage, linear classifiers, basis expansions, additive models' },
    { title: 'Flexible Imputation of Missing Data, 2nd edition', by: 'Stef van Buuren (free online)', kind: 'book', url: 'https://stefvanbuuren.name/fimd/' },
  ],
  'hl-neural-nets': [
    { ...GERON, where: 'Chapters 9–11: neural networks, PyTorch, training deep networks' },
    { ...UDL, where: 'Chapters 3–7' },
    { title: 'Neural Networks: Zero to Hero', by: 'Andrej Karpathy (free videos)', kind: 'course', url: 'https://karpathy.ai/zero-to-hero.html' },
  ],
  'hl-deep-learning': [
    { ...GERON, where: 'Chapters 12–15: CNNs, RNNs, attention, transformers' },
    { ...D2L, where: 'Chapters 7–11' },
    { ...ISLP, where: 'Chapter 10, Deep Learning' },
  ],

  /* ------------------------------- The Forge ------------------------------- */
  'fg-framework': [
    { ...DLSYS, where: 'The "Needle" framework assignments' },
    { ...GERON, where: 'Chapter 10, Building Neural Networks with PyTorch; Appendix A, Autodiff' },
    { ...MLSYS, where: 'Volume I, ML Frameworks' },
    { title: 'micrograd', by: 'Andrej Karpathy (open source)', kind: 'site', url: 'https://github.com/karpathy/micrograd' },
    { title: 'A Recipe for Training Neural Networks', by: 'Andrej Karpathy (2019, free)', kind: 'site', url: 'https://karpathy.github.io/2019/04/25/recipe/' },
  ],
  'fg-llm-apps': [
    { ...AIE, where: 'Chapters 5–6: prompt engineering, RAG and agents' },
    { title: 'Building effective agents', by: 'Anthropic engineering blog (free)', kind: 'site', url: 'https://www.anthropic.com/engineering/building-effective-agents' },
  ],
  'fg-ai-engineering': [
    { ...AIE, where: 'Chapters 3–6 and 10: evaluation, choosing models, defensive prompt engineering, RAG, architecture' },
    { title: 'Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena', by: 'Zheng et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2306.05685' },
    { title: 'OWASP Top 10 for Large Language Model Applications', by: 'OWASP Foundation (free)', kind: 'site', url: 'https://owasp.org/www-project-top-10-for-large-language-model-applications/' },
  ],
  'fg-agents': [
    { ...AIE, where: 'Chapter 6, RAG and Agents (tools, planning, failure modes, memory)' },
    { ...MLSYS, where: 'Volume III: Context Engineering, Tool Calling, Agent Sandboxes, The Agent Harness, Agent Evaluation, Multi-Agent Coordination' },
    { title: 'ReAct: Synergizing Reasoning and Acting in Language Models', by: 'Yao et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2210.03629' },
    { title: 'Model Context Protocol documentation', by: 'modelcontextprotocol.io (free)', kind: 'site', url: 'https://modelcontextprotocol.io/' },
    { title: 'Effective context engineering for AI agents', by: 'Anthropic engineering blog (2025, free)', kind: 'site', url: 'https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents' },
    { title: 'Context Engineering', by: 'LangChain blog (2025, free)', kind: 'site', url: 'https://www.langchain.com/blog/context-engineering-for-agents' },
  ],
  'fg-fine-tuning': [
    { ...AIE, where: 'Chapters 7–8: fine-tuning (memory maths, PEFT, model merging) and dataset engineering' },
    { title: 'LoRA: Low-Rank Adaptation of Large Language Models', by: 'Hu et al. (2021)', kind: 'paper', url: 'https://arxiv.org/abs/2106.09685' },
    { title: 'QLoRA: Efficient Finetuning of Quantized LLMs', by: 'Dettmers et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2305.14314' },
    { title: 'Editing Models with Task Arithmetic', by: 'Ilharco et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2212.04089' },
  ],
  'fg-data': [
    { ...DMLS, where: 'Chapters 3–5: data engineering, training data, feature engineering' },
    { ...DDIA, where: 'Chapter 4, Storage and Retrieval (vector and full-text indexes)' },
  ],
  'fg-training': [
    { ...MLSYS, where: 'Volume I, Model Training; Volume II, Distributed Training' },
    { title: 'The Ultra-Scale Playbook', by: 'Hugging Face (free online)', kind: 'site', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
    { ...GERON, where: 'Appendix B, Mixed Precision and Quantization' },
  ],
  'fg-inference': [
    { ...AIE, where: 'Chapter 9, Inference Optimization' },
    { ...MLSYS, where: 'Volume I, Model Serving' },
  ],
  'fg-mlops': [
    { ...DMLS, where: 'Chapters 7–10: deployment, distribution shift, continual learning, MLOps infrastructure' },
    { ...MLSYS, where: 'Volume I, ML Operations' },
  ],
  'fg-production': [
    { ...DMLS, where: 'Chapter 2 (objectives and requirements), Chapter 7 (batch versus online prediction) and Chapters 9–11 (testing in production, ML platforms, the human side)' },
    { title: 'The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction', by: 'Breck et al., Google (2017)', kind: 'paper', url: 'https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/' },
    { title: 'Hidden Technical Debt in Machine Learning Systems', by: 'Sculley et al. (NeurIPS 2015)', kind: 'paper', url: 'https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html' },
    { title: 'Beyond Accuracy: Behavioral Testing of NLP Models with CheckList', by: 'Ribeiro et al. (ACL 2020)', kind: 'paper', url: 'https://arxiv.org/abs/2005.04118' },
  ],
  'fg-system-design': [
    { ...DMLS, where: 'Chapters 1–2: ML systems and their design' },
    { ...DDIA, where: 'Chapters 1–2: trade-offs and nonfunctional requirements' },
  ],
  'fg-responsible': [
    { title: 'Fairness and Machine Learning', by: 'Barocas, Hardt & Narayanan (MIT Press; free online)', kind: 'book', url: 'https://fairmlbook.org/' },
    { title: 'The Algorithmic Foundations of Differential Privacy', by: 'Dwork & Roth (free PDF)', kind: 'book', url: 'https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf' },
    { ...MLSYS, where: 'Volume II: Security & Privacy, Robust AI, Responsible AI' },
    { title: 'AI Risk Management Framework', by: 'NIST (free)', kind: 'site', url: 'https://www.nist.gov/itl/ai-risk-management-framework' },
    { title: 'A Framework for Understanding Sources of Harm throughout the Machine Learning Life Cycle', by: 'Suresh & Guttag (2021)', kind: 'paper', url: 'https://arxiv.org/abs/1901.10002' },
  ],

  /* ---------------------------- Attention Heads ---------------------------- */
  'ah-vision': [
    { ...GERON, where: 'Chapter 12 (CNN architectures, detection, segmentation) and Chapter 16 (vision transformers)' },
    { ...D2L, where: 'Chapters 8 and 14: modern CNNs, computer vision' },
    { ...CS231N, where: 'Module 2, Convolutional Neural Networks' },
  ],
  'ah-language': [
    { title: 'Speech and Language Processing, 3rd edition draft', by: 'Jurafsky & Martin (free online)', kind: 'book', url: 'https://web.stanford.edu/~jurafsky/slp3/' },
    { ...GERON, where: 'Chapters 14–15: encoder–decoders, beam search, encoder-only transformers' },
    { ...CS224N, where: 'Lectures on word vectors, sequence-to-sequence models and pretraining' },
    { title: 'Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks', by: 'Reimers & Gurevych (2019)', kind: 'paper', url: 'https://arxiv.org/abs/1908.10084' },
  ],
  'ah-multimodal': [
    { ...GERON, where: 'Chapter 16, Vision and Multimodal Transformers' },
    { title: 'Learning Transferable Visual Models From Natural Language Supervision (CLIP)', by: 'Radford et al. (2021)', kind: 'paper', url: 'https://arxiv.org/abs/2103.00020' },
    { title: 'Visual Instruction Tuning (LLaVA)', by: 'Liu et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2304.08485' },
    { title: 'High-Resolution Image Synthesis with Latent Diffusion Models', by: 'Rombach et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2112.10752' },
  ],
  'ah-time-series': [
    { title: 'Forecasting: Principles and Practice, 3rd edition', by: 'Hyndman & Athanasopoulos (free online)', kind: 'book', url: 'https://otexts.com/fpp3/' },
    { ...GERON, where: 'Chapter 13, Processing Sequences Using RNNs and CNNs (forecasting a time series)' },
  ],
  'ah-recsys': [
    { ...D2L, where: 'Chapter 21, Recommender Systems' },
    { title: 'Deep Neural Networks for YouTube Recommendations', by: 'Covington, Adams & Sargin (RecSys 2016)', kind: 'paper', url: 'https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/' },
    { title: 'Deep & Cross Network for Ad Click Predictions', by: 'Wang et al. (2017)', kind: 'paper', url: 'https://arxiv.org/abs/1708.05123' },
    { ...DMLS, where: 'Chapter 8 (degenerate feedback loops)' },
  ],
  'ah-graphs': [
    { title: 'Graph Representation Learning', by: 'William L. Hamilton (free online)', kind: 'book', url: 'https://www.cs.mcgill.ca/~wlh/grl_book/' },
    { ...UDL, where: 'Chapter 13, Graph Neural Networks' },
    { title: 'CS224W: Machine Learning with Graphs', by: 'Stanford (free lectures)', kind: 'course', url: 'https://web.stanford.edu/class/cs224w/' },
    { title: 'A Gentle Introduction to Graph Neural Networks', by: 'Sanchez-Lengeling et al., Distill (free)', kind: 'site', url: 'https://distill.pub/2021/gnn-intro/' },
  ],
  'ah-causal': [
    { ...WHATIF, where: 'Parts I–II: causal inference without and with models' },
    { ...CAUSAL_MIXTAPE, where: 'Chapters 3–10: DAGs, potential outcomes, matching, regression discontinuity, instruments, panel data, difference-in-differences, synthetic control' },
    { title: 'Causal Inference for the Brave and True', by: 'Matheus Facure (free online)', kind: 'book', url: 'https://matheusfacure.github.io/python-causality-handbook/' },
  ],

  /* ----------------------------- Compute Graph ----------------------------- */
  'cg-data-systems': [
    { ...DDIA, where: 'Chapters 1–10: requirements, data models, storage, encoding, replication, sharding, transactions, distributed systems and consensus' },
    { title: 'Distributed Systems (6.5840)', by: 'MIT (free lectures and labs)', kind: 'course', url: 'https://pdos.csail.mit.edu/6.824/' },
    { title: 'Database Internals', by: 'Alex Petrov (O’Reilly, 2019)', kind: 'book' },
  ],
  'cg-dataflow': [
    { ...DDIA, where: 'Chapters 11–13: batch processing, stream processing, a philosophy of streaming systems' },
    { title: 'The Dataflow Model', by: 'Akidau et al. (VLDB 2015)', kind: 'paper', url: 'https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf' },
    { title: 'Streaming Systems', by: 'Akidau, Chernyak & Lax (O’Reilly, 2018)', kind: 'book' },
  ],
  'cg-frameworks': [
    { ...DLSYS, where: 'Lectures on automatic differentiation, hardware acceleration and the Needle framework' },
    { ...MLSYS, where: 'Volume I, ML Frameworks' },
    { title: 'PyTorch internals', by: 'Edward Z. Yang (free blog post)', kind: 'site', url: 'https://blog.ezyang.com/2019/05/pytorch-internals/' },
    { title: 'PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation', by: 'Ansel et al. (ASPLOS 2024)', kind: 'paper', url: 'https://pytorch.org/assets/pytorch2-2.pdf' },
  ],
  'cg-gpu': [
    { title: 'CUDA Programming Guide', by: 'NVIDIA (free)', kind: 'site', url: 'https://docs.nvidia.com/cuda/cuda-programming-guide/' },
    { title: 'Programming Massively Parallel Processors, 4th edition', by: 'Hwu, Kirk & El Hajj (Morgan Kaufmann, 2022)', kind: 'book' },
    { title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness', by: 'Dao et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2205.14135' },
    { ...SCALING_BOOK, where: 'How to Think About GPUs' },
  ],
  'cg-efficient': [
    { ...EFFICIENTML, where: 'Lectures on pruning, quantisation, distillation and TinyML' },
    { ...MLSYS, where: 'Volume I: Data Selection, Model Compression; Volume II: Edge Intelligence, Sustainable AI' },
    { ...GERON, where: 'Chapter 17 (speeding up transformers) and Appendix B (mixed precision and quantisation)' },
    { title: 'Distilling the Knowledge in a Neural Network', by: 'Hinton, Vinyals & Dean (2015)', kind: 'paper', url: 'https://arxiv.org/abs/1503.02531' },
  ],
  'cg-distributed': [
    { ...MLSYS, where: 'Volume II: Compute Infrastructure, Network Fabrics, Collective Communication, Distributed Training, Fault Tolerance, Serving at Scale' },
    SCALING_BOOK,
    { title: 'ZeRO: Memory Optimizations Toward Training Trillion Parameter Models', by: 'Rajbhandari et al. (2019)', kind: 'paper', url: 'https://arxiv.org/abs/1910.02054' },
    { title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention', by: 'Kwon et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2309.06180' },
  ],

  /* ----------------------------- Latent Space ----------------------------- */
  'ls-theory': [
    { ...UML, where: 'Parts I–II' },
    { ...ISLP, where: 'Section 10.8, Interpolation and Double Descent' },
  ],
  'ls-probabilistic': [
    { ...PML, where: 'Book 2: inference, Gaussian processes' },
    { title: 'Gaussian Processes for Machine Learning', by: 'Rasmussen & Williams (free online)', kind: 'book', url: 'https://gaussianprocess.org/gpml/' },
  ],
  'ls-transformers': [
    { ...LLM_SCRATCH, where: 'Chapters 2–4: tokens, attention, a GPT from scratch' },
    { ...GERON, where: 'Chapters 15 and 17: transformers and speeding them up' },
    { ...CS336, where: 'Lectures on architectures and scaling' },
  ],
  'ls-modern-llms': [
    { ...CS336, where: 'Lectures on data, architectures, mixture-of-experts and scaling laws' },
    { title: 'The Llama 3 Herd of Models', by: 'Llama Team, Meta (2024)', kind: 'paper', url: 'https://arxiv.org/abs/2407.21783' },
    { title: 'DeepSeek-V3 Technical Report', by: 'DeepSeek-AI (2024)', kind: 'paper', url: 'https://arxiv.org/abs/2412.19437' },
    { title: 'The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale', by: 'Penedo et al. (2024)', kind: 'paper', url: 'https://arxiv.org/abs/2406.17557' },
    { title: 'Mamba: Linear-Time Sequence Modeling with Selective State Spaces', by: 'Gu & Dao (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2312.00752' },
  ],
  'ls-generative': [
    { ...GERON, where: 'Chapter 18, Autoencoders, GANs and Diffusion Models' },
    { ...UDL, where: 'Chapters 14–18' },
  ],
  'ls-rl': [
    { ...SUTTON, where: 'Parts I–II' },
    { ...GERON, where: 'Chapter 19, Reinforcement Learning' },
    SPINNINGUP,
  ],
  'ls-post-training': [
    { ...LLM_SCRATCH, where: 'Chapters 6–7 and Appendix E: fine-tuning and LoRA' },
    { ...AIE, where: 'Chapter 2 (post-training) and Chapter 7 (fine-tuning)' },
    { title: 'Reinforcement Learning from Human Feedback', by: 'Nathan Lambert (free online)', kind: 'book', url: 'https://rlhfbook.com/' },
  ],
  'ls-reasoning': [
    { title: 'Chain-of-Thought Prompting Elicits Reasoning in Large Language Models', by: 'Wei et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2201.11903' },
    { title: 'Language Models Don’t Always Say What They Think', by: 'Turpin et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2305.04388' },
    { title: 'Let’s Verify Step by Step', by: 'Lightman et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2305.20050' },
    { title: 'DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning', by: 'DeepSeek-AI (2025)', kind: 'paper', url: 'https://arxiv.org/abs/2501.12948' },
    { ...MLSYS, where: 'Volume III: Test-Time Compute; Reinforcement Learning from Verifiable Rewards' },
  ],
  'ls-interpretability': [
    { title: 'Transformer Circuits Thread', by: 'Anthropic interpretability team (free)', kind: 'site', url: 'https://transformer-circuits.pub/' },
    { title: 'Interpretable Machine Learning', by: 'Christoph Molnar (free online)', kind: 'book', url: 'https://christophm.github.io/interpretable-ml-book/' },
  ],
  'ls-safety': [
    { title: 'Introduction to AI Safety, Ethics, and Society', by: 'Dan Hendrycks (free online)', kind: 'book', url: 'https://www.aisafetybook.com/' },
    { title: 'Concrete Problems in AI Safety', by: 'Amodei et al. (2016)', kind: 'paper', url: 'https://arxiv.org/abs/1606.06565' },
    { title: 'AI Control: Improving Safety Despite Intentional Subversion', by: 'Greenblatt et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2312.06942' },
    { title: 'Weak-to-Strong Generalization', by: 'Burns et al. (2023)', kind: 'paper', url: 'https://arxiv.org/abs/2312.09390' },
    { title: 'International AI Safety Report', by: 'Independent expert panel chaired by Yoshua Bengio (free)', kind: 'site', url: 'https://internationalaisafetyreport.org/' },
  ],
  'ls-research': [
    { title: 'How to Read a Paper', by: 'S. Keshav (free PDF)', kind: 'paper', url: 'https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf' },
    { title: 'Troubling Trends in Machine Learning Scholarship', by: 'Lipton & Steinhardt (2018)', kind: 'paper', url: 'https://arxiv.org/abs/1807.03341' },
  ],

  /* ------------------------------ Output Layer ------------------------------ */
  'ol-breaking-in': [{ ...AIE, where: 'Chapter 1, The AI Engineering Stack' }],
  'ol-interviews': [
    { title: 'Machine Learning Interviews', by: 'Chip Huyen (free online)', kind: 'book', url: 'https://huyenchip.com/ml-interviews-book/' },
    { ...DMLS, where: 'Chapter 2, Introduction to Machine Learning Systems Design' },
  ],
  'ol-conditions': [
    { title: 'Yes, You Can Use AI in Our Interviews', by: 'Canva Engineering Blog (free)', kind: 'site', url: 'https://canva.dev/blog/engineering/yes-you-can-use-ai-in-our-interviews' },
    { title: 'Tech Interview Handbook', by: 'Yangshun Tay (free online)', kind: 'site', url: 'https://www.techinterviewhandbook.org/' },
    { title: 'Fearless Salary Negotiation', by: 'Josh Doody (free articles)', kind: 'site', url: 'https://fearlesssalarynegotiation.com/' },
    { title: 'Levels.fyi', by: 'Crowd-sourced pay data (free)', kind: 'site', url: 'https://www.levels.fyi/' },
  ],
  'ol-edge': [{ title: 'Machine Learning Interviews', by: 'Chip Huyen (free online)', kind: 'book', url: 'https://huyenchip.com/ml-interviews-book/' }],

  /* ----------------------------- Backward Pass ----------------------------- */
  'bp-math-maturity': [
    { title: 'Book of Proof, 3rd edition', by: 'Richard Hammack (free online)', kind: 'book', url: 'https://richardhammack.github.io/BookOfProof/' },
    { title: 'Understanding Analysis, 2nd edition', by: 'Stephen Abbott (Springer, 2015)', kind: 'book' },
    { title: 'Matrix Analysis, 2nd edition', by: 'Horn & Johnson (Cambridge, 2012)', kind: 'book' },
    { title: 'Probability: Theory and Examples', by: 'Rick Durrett (free PDF)', kind: 'book', url: 'https://services.math.duke.edu/~rtd/PTE/PTE5_011119.pdf' },
    { title: 'High-Dimensional Probability', by: 'Roman Vershynin (free online)', kind: 'book', url: 'https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html' },
  ],
  'bp-optimization': [
    { ...BOYD, where: 'Chapters 2–5: convex sets, convex functions, convex problems, duality' },
    { title: 'Convex Optimization: Algorithms and Complexity', by: 'Sébastien Bubeck (free online)', kind: 'book', url: 'https://arxiv.org/abs/1405.4980' },
    { title: 'Optimization Methods for Large-Scale Machine Learning', by: 'Bottou, Curtis & Nocedal (2018)', kind: 'paper', url: 'https://arxiv.org/abs/1606.04838' },
    { title: 'Numerical Optimization, 2nd edition', by: 'Nocedal & Wright (Springer, 2006)', kind: 'book' },
  ],
  'bp-learning-theory': [
    { ...UML, where: 'Chapters 13 (stability), 16 (kernels), 26 (Rademacher complexities) and 31 (PAC-Bayes)' },
    { title: 'Foundations of Machine Learning, 2nd edition', by: 'Mohri, Rostamizadeh & Talwalkar (MIT Press; free online)', kind: 'book', url: 'https://cs.nyu.edu/~mohri/mlbook/' },
    { title: 'Learning Theory from First Principles', by: 'Francis Bach (MIT Press, 2024; free PDF)', kind: 'book', url: 'https://www.di.ens.fr/~fbach/ltfp_book.pdf' },
    { title: 'Neural Tangent Kernel: Convergence and Generalization in Neural Networks', by: 'Jacot, Gabriel & Hongler (2018)', kind: 'paper', url: 'https://arxiv.org/abs/1806.07572' },
    { title: 'Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer', by: 'Yang et al. (2022)', kind: 'paper', url: 'https://arxiv.org/abs/2203.03466' },
  ],
  'bp-graphical-models': [
    { title: 'Pattern Recognition and Machine Learning', by: 'Christopher M. Bishop (Springer, 2006; free PDF)', kind: 'book', url: 'https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/', where: 'Chapters 8–9 and 13: graphical models, mixtures and EM, sequential data' },
    { title: 'Probabilistic Graphical Models: Principles and Techniques', by: 'Koller & Friedman (MIT Press, 2009)', kind: 'book' },
    { title: 'Information Theory, Inference, and Learning Algorithms', by: 'David J. C. MacKay (free online)', kind: 'book', url: 'https://www.inference.org.uk/mackay/itila/' },
    { title: 'Elements of Information Theory, 2nd edition', by: 'Cover & Thomas (Wiley, 2006)', kind: 'book' },
  ],
  'bp-research-methods': [
    { title: 'You and Your Research', by: 'Richard Hamming (1986 talk, free transcript)', kind: 'site', url: 'https://www.cs.virginia.edu/~robins/YouAndYourResearch.html' },
    { title: 'How to Write a Great Research Paper', by: 'Simon Peyton Jones (free talk)', kind: 'site', url: 'https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/' },
    { title: 'Writing Science', by: 'Joshua Schimel (Oxford, 2012)', kind: 'book' },
    { title: 'Accounting for Variance in Machine Learning Benchmarks', by: 'Bouthillier et al. (2021)', kind: 'paper', url: 'https://arxiv.org/abs/2103.03098' },
    { title: 'Deep Reinforcement Learning that Matters', by: 'Henderson et al. (2018)', kind: 'paper', url: 'https://arxiv.org/abs/1709.06560' },
  ],
  'bp-phd-path': [
    { title: 'A Survival Guide to a PhD', by: 'Andrej Karpathy (free blog post)', kind: 'site', url: 'https://karpathy.github.io/2016/09/07/phd/' },
    { title: 'Machine Learning PhD Applications: Everything You Need to Know', by: 'Tim Dettmers (free blog post)', kind: 'site', url: 'https://timdettmers.com/2018/11/26/phd-applications/' },
    { title: 'The 2026 AI Index Report: Education', by: 'Stanford HAI (free)', kind: 'site', url: 'https://hai.stanford.edu/ai-index/2026-ai-index-report/education' },
  ],
};

export function readingsFor(moduleId: string): Reading[] {
  return READINGS[moduleId] ?? [];
}

/** The core shelf: the books and courses most modules point to (shown in the Library). */
export const SHELF: Reading[] = [GERON, ISLP, DMLS, AIE, DDIA, LLM_SCRATCH, MLSYS, D2L, DLBOOK, UDL, MML, PML, ESL, SUTTON, UML, BOYD, WHATIF, CAUSAL_MIXTAPE, SCALING_BOOK, CS229, CS231N, CS224N, CS336, DLSYS, EFFICIENTML, SPINNINGUP];
