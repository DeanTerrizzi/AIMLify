## Version 0.6.0 — Validation 🔍

You wouldn't trust a model that nobody had validated, and a course deserves the same care. For this release, everything in AIMLify was read again from start to finish, and anything doubtful was checked against the original papers and documentation. The app also works offline now, runs in a browser, and has four new labs.

**Checked from start to finish**

- **Facts.** The review covered all 289 lessons, along with the problems, exams, flashcards, glossary and projects. If you learnt from an earlier version, these are the corrections worth knowing:
  - Without bias correction, Adam's first steps are too *large*, not too small.
  - With ridge or lasso, a feature measured in kilometres needs a weight 1,000 times bigger than the same feature in metres, so it's penalised *more*. A quiz had this the wrong way round.
  - A few things have changed in the world: the Model Context Protocol dropped its opening handshake in July 2026, SAM 3 can segment from a text prompt, and the US "four-fifths" hiring guidelines are being withdrawn.
- **Questions that don't give themselves away.** The right option used to be the longest one nine times in ten, which was enough to pass some exams without reading the questions. Now picking the longest does no better than guessing. If you passed an exam in an earlier version, a retake will tell you more.
- **Fairer marking.** Five number questions refused the rounded answer shown in their own solution. They accept it now.
- **Stricter exercises.** The coding exercises were tested with about 11,000 small mistakes, and 185 exercises now have better tests. Anything you've finished stays finished.
- **Formulas.** Sizes and spacing were slightly off in every formula, because two versions of the maths library had been mixed. They're now drawn as they should be.
- **Spotted a mistake?** Lessons, problems, labs, project steps, flashcards, exam questions and glossary terms now have a "Report it on GitHub" link. You need a free GitHub account, and reports are public.

**Works offline**

- Python and NumPy are now part of the app, so most exercises run without a connection from the start.
- Other packages, such as pandas and scikit-learn, stay on your device after their first download. You can also download them all in advance in Settings.

**AIMLify in your browser**

- The full app now runs at [deanterrizzi.github.io/AIMLify](https://deanterrizzi.github.io/AIMLify/), with nothing to install. It suits Chromebooks, iPhones and computers where you can't install apps.
- Add it to your Home Screen, Dock or desktop to open it like an app. Settings can save everything for offline use.
- It needs a fairly recent browser: Chrome or Edge 112, Firefox 128 or Safari 16.4, or later.
- Progress is saved in that browser only, so export a backup now and then.

**Your progress on two devices**

- Importing a backup now shows you what's in it, and combines it with the progress you already have. Everything is counted once. You can also replace your progress instead, and undo either for 30 days.
- A new installation can start from a backup, right on the welcome screen.
- Backups now include the code you've typed into exercises.

**Study reminders on phones**

- The Android and iOS apps can remind you on days you haven't studied yet, with your streak and the flashcards that are due.
- They're off until you turn them on. Your phone creates them itself, so nothing is sent anywhere, and they stop after two weeks if you don't open the app.

**Four new labs (80 in all)**

- **Matching Images to Text (CLIP)**: train two tiny encoders to match pictures to captions, then have them name pictures they were never trained to name.
- **Bayesian Networks: Explaining Away**: say what you've observed, and watch two unrelated causes compete to explain an alert.
- **Best of N: Votes and Verifiers**: sample many answers and pick one. See when voting makes a model worse, and how a verifier's mistakes limit the gains.
- **Catching an Untrusted Model**: run an AI control protocol with a limited budget for audits, against an attacker that knows what your monitor looks for.

**Better on phones**

- Every page now fits a screen 360 pixels wide, the most common size on Android.
- Napkin Math and Shape Sprint have a Submit button, because the iPhone's number keyboard has no Enter key. You can also type a decimal comma.

**Also**

- "Up next" no longer suggests lessons you've already finished.
- A new flashcard covers NVIDIA's B200, for 440 in all.
- The desktop versions include the latest security fixes for Electron, the engine they run on.

## Version 0.5.0 — Convergence 🎓

AIMLify now goes all the way: from your first line of maths and code to the mathematics, systems and research methods of a PhD. This release brings three new tracks, 173 new lessons, 34 new labs and ten new projects. There are also three new exams, full interview loops, a glossary and further reading for every module.

**Eight tracks, 289 lessons, about 112 hours**

- **Start from zero.** Two new Input Layer modules assume nothing but arithmetic:
  - **Maths from Zero**: functions, graphs and slopes, powers and logarithms, and reading maths notation.
  - **Python from Zero**: your first programs, decisions and loops, functions, lists and dictionaries, classes and errors.
- **New lessons in existing Input Layer modules**: norms and projections, multivariable calculus and Taylor series, constrained optimisation, the multivariate Gaussian, Monte Carlo, inference for regression, multiple testing, the command line, Docker and the cloud, and data formats.
- **Hidden Layers** gains two modules:
  - **Running an ML Project**: framing a problem and beating a baseline, exploring data, feature engineering, training data, and hyperparameter search without fooling yourself.
  - **Statistical Learning**: GLMs, LDA and QDA, model selection and shrinkage, splines and GAMs, survival analysis and missing data.
- **The Forge** gains five modules:
  - **AI Engineering**: evaluating open-ended outputs, choosing a model, prompt injection, advanced RAG, and the architecture of an AI application.
  - **Agents**: the agent loop, tool design and MCP, context engineering, planning and multi-agent systems, sandboxes and durable execution, and evaluating agents.
  - **Fine-Tuning**: memory budgets, LoRA and QLoRA, curating data, synthetic data and distillation, and model merging.
  - **ML in Production**: objectives and requirements, batch versus online prediction, testing ML systems, continual learning, ML platforms and the human side.
  - **Responsible AI**: fairness, privacy and differential privacy, attacks on ML systems, and governance.
- **Attention Heads** (new, Specialist): computer vision, language and speech, multimodal models, time series and forecasting, recommender systems, graph machine learning and causal inference.
- **Compute Graph** (new, Systems): six modules.
  - Data-intensive systems: storage engines, replication, sharding, transactions and consensus.
  - Batch and stream processing.
  - How ML frameworks work inside.
  - GPU programming, from the CUDA model to FlashAttention.
  - Efficient models.
  - Distributed training and serving.
- **Latent Space** gains three modules: Building Modern LLMs, Reasoning & Test-Time Compute, and AI Safety Research. Existing modules gain lessons on:
  - normalising flows and flow matching, and score-based models;
  - deep Q-networks and their successors, and model-based and offline RL;
  - activation patching and sparse autoencoders.
- **Output Layer** gains **Interviews Under Real Conditions**: AI-assisted coding rounds, take-home assignments, the interview day, and offers and negotiation. The study plan is now six plans, one for each of six goals.
- **Backward Pass** (new, Doctoral): six modules.
  - Mathematical maturity: proofs, real and matrix analysis, measure-theoretic probability and concentration.
  - Optimisation theory.
  - Statistical learning theory: Rademacher complexity, kernels, PAC-Bayes, the neural tangent kernel and μP.
  - Graphical models and information theory.
  - Research methods.
  - The PhD path.
- **Your Path**: a new page lays out all eight tracks. A 12-question placement quiz suggests where to start.

**34 new labs (76 in all)**

Labs where you can:

- Watch LSM-trees and B-trees store data, replicas lag and quorums vote, keys move under consistent hashing, and late events meet a watermark.
- Tile a matrix multiplication, step through an all-reduce, save activations or recompute them, and prune a network.
- Route tokens through a mixture of experts, read a sparse autoencoder's features, train a policy with DPO and speed up decoding speculatively.
- Break a chain of prompt injections, trade off fairness definitions and add differential-privacy noise.
- Fit splines, survival curves and forecasts, and see beam search, non-maximum suppression, contrastive collapse and message passing at work.
- Choose good and bad controls in a causal graph, and compare convergence rates, concentration bounds and kernels.

**Ten new projects (14 in all), in three kinds**

- **Portfolio projects**:
  - **The Agent Harness** (7 steps): an agent with tools and guards against prompt injection, measured over hundreds of trials.
  - **The Recommender** (6 steps): from popularity to EASE and implicit ALS, evaluated the honest way.
  - **FlashAttention from Scratch** (6 steps): tiled attention forward and backward, with exact memory-traffic accounting and an optional GPU notebook.
- **Paper replications**, small enough to run in the app: Memorising Random Labels, Double Descent, The Lottery Ticket Hypothesis, Label Smoothing and Calibration, Scaling Laws, and Direct Preference Optimisation. Each tests the paper's claims and tells you which ones held up.
- **Your First Paper** (8 steps): preregister your hypotheses, run a pilot, run a confirmatory study with enough seeds, and write it up.

**Practice, exams and flashcards**

- **273 new practice problems (448 in all)** in 12 new topics:
  - statistical learning, learning theory, computer vision, language and speech;
  - recommender systems, time series, graph learning, data systems;
  - GPUs and efficiency, causal inference, research methods and AI safety.
- **42 new coding problems**, including 18 AI-assisted ones: an assistant has written a plausible draft, and you find and fix its bugs.
- **Three new exams**: Attention Heads, Compute Graph, and the 60-minute Backward Pass qualifying exam, modelled on a PhD qualifying exam. The eight exams now hold 655 questions and 21 coding tasks.
- **255 new flashcards (439 in all)** in 13 new decks.

**Interview practice under real conditions**

- **Coding Round**: a coding judge with a clock, in four formats: algorithms, ML coding, AI-assisted and mixed. You get no hints until time is up.
- **Interview Loops**: a full onsite in one sitting, with four timed rounds for the role you choose. Coding and knowledge rounds are marked for you. You grade design, research-talk and behavioural rounds against a rubric after seeing a model answer.
- Mock interviews, readiness scores and role recommendations now cover the new modules, topics, exams and projects. Readiness also counts interview loops and coding rounds.

**Study tools**

- **Glossary**: 454 terms in plain words, each linked to the lesson that teaches it. Search finds them too.
- **Go deeper**: further reading for every module, with books by chapter, papers and free courses.
- **Notes**: write notes on any lesson, read them all on the My notes page and export them as Markdown.
- **Cheat sheets**: one for every module. The new Library page gathers them all, with the bookshelf.

**And also**

- 18 new achievements (61 in all). There is one for each new track, and others for replications, your first paper and passing quals.
- Linux: an AppImage joins the macOS, Windows, Android and iOS apps.
- Faster start-up, especially on phones. Lessons load when you open them, and practice problems, flashcards and exams are prepared when the app is built.
- Wide formulas shrink to fit on phones.
- Ask the Docs still searches the 116 lessons its labelled questions were written for, so its evaluation stays correct as the app grows. The project explains why.
- Fixed: moving to the next lesson or problem could show the previous exercise's code, and save it over the new exercise's draft.

## Version 0.2.0 — Proof of Skill 🛠️

Lessons teach you; this release is about showing what you can do. Build real projects that end up on your GitHub, sit a timed exam for each track, and see how ready you are for the role you want.

**Four portfolio projects**

Each project is a series of steps. You write real Python files, and real pytest tests check them, right in the app. Hints point you the right way but never hand you the answer. At the end you write a short README and export a GitHub-ready repository with your code, tests, results, a licence and a continuous-integration workflow.

- **Your own PyTorch** (7 steps): tensors that work out their own gradients, the operations and losses that matter, layers, optimisers and data loaders, then train it to read handwritten digits.
- **Tiny GPT** (6 steps): character and BPE tokenizers, embeddings, layer norm, causal self-attention and transformer blocks, all on the library you built, trained on Shakespeare until it writes something like a play.
- **Ask the Docs** (7 steps): question answering over AIMLify's own lessons, with BM25, vector and hybrid search, measured on 159 labelled questions, and answers that cite their sources and decline when the lessons don't cover the question.
- **Ship It** (6 steps): a churn model taken to production, with validated requests, one feature pipeline for training and serving, a chosen decision threshold, a versioned model file, a web service in Docker, and monitoring for drift and latency through six simulated weeks.

Two optional Colab notebooks go further on a free GPU: port your Tiny GPT to PyTorch and check it matches, and add a free open-source language model to Ask the Docs.

**Track exams**

- One timed exam for each track, drawn from 301 questions and 12 coding tasks: 45 minutes for the technical tracks (27 questions and a coding task) and 40 minutes of interview-judgement scenarios for the Output Layer.
- Pass at 70%. Retake whenever you like: you get questions you haven't seen first.
- A full review afterwards: every answer explained, a score for each topic, and the modules to revisit.

**Readiness for five roles**

- A score from 0 to 100 for ML Engineer, AI Engineer, Infrastructure, Research and Data Science, built from what you've shown in the app: lessons and quizzes, practice problems, exams, projects and interview practice. System design counts for every role.
- Home shows your target role and the three steps most likely to raise it; Profile shows all five.
- It's a guide to what to do next, not a promise of a job.

**And also**

- 9 new achievements (43 in all) for projects, exams and readiness.
- Search finds projects and exams.
- Mock interviews count towards readiness for the role you practised, and readiness links can open one for that role.

## Version 0.1.0 — First Epoch 🌱

The first release of AIMLify: a complete path from your first line of NumPy to transformers, GPUs, post-training and research, with the interview preparation to get hired at the end.

**Five tracks, 116 lessons**

- **Input Layer** (Beginner): what ML is and the roles in the field, Python and NumPy, linear algebra, calculus and optimisation, probability and information, statistics and A/B testing, SQL, data cleaning and engineering habits.
- **Hidden Layers** (Intermediate): linear and logistic regression, losses, bias and variance, regularisation, honest evaluation (metrics, ROC and PR curves, cross-validation, leakage, calibration), trees and ensembles, SVMs, clustering and PCA, neural networks from scratch, CNNs, RNNs, embeddings, attention and transfer learning.
- **The Forge** (Engineering): build your own PyTorch (tensors, autograd, modules), then real PyTorch; LLM engineering (prompting and structured output, RAG, tools and agents, evals, fine-tuning with LoRA); data pipelines, feature stores and vector search; GPUs, mixed precision, distributed training and training cost; inference, KV caches, quantisation and fast decoding; MLOps; and ML system design.
- **Latent Space** (Advanced): learning theory and double descent, Bayesian ML and Gaussian processes, transformers in depth (tokens and positions, scaling laws, mixture of experts and state space models), generative models (VAEs, GANs, diffusion, decoding), reinforcement learning, post-training (instruction tuning, RLHF, DPO, reasoning models), interpretability and robustness, and research rigour.
- **Output Layer** (Career): where AI and ML engineers work, degrees and other ways in, how hiring works, coding, ML, system design and behavioural rounds, portfolio projects, your resume and network, and a 16-week study plan.

**42 interactive labs**

Train a neural network and watch its decision boundary form; step through gradient descent and optimisers; see vanishing gradients, convolutions and attention heads; build a BPE tokenizer; sample from a language model; run a 2-D diffusion model; compare retrievers on a RAG task; size GPU memory, read the roofline, plan parallelism, quantise weights and batch requests; find the compute-optimal model size; explore ROC curves, leakage, calibration and drift; and train Q-learning agents and bandits.

**Real code**

- 123 Python exercises with hidden tests, running locally with NumPy, pandas, scikit-learn, SciPy and matplotlib.
- Three Colab notebooks with real PyTorch on a free GPU: PyTorch basics, a tiny GPT you train on Shakespeare, and a GPU speed lab.

**Practice and interviews**

- 175 practice problems in 15 topics, from easy to expert, including 22 coding challenges, with hints and full solutions, plus a daily challenge.
- Drills: the Napkin Math Sprint, the Training Run Doctor, the Metrics & Probability Gauntlet and the Tensor Shape Sprint.
- Timed mock interviews for ML engineers, AI engineers, infrastructure, research, data science and system design.
- 184 flashcards in 12 spaced-repetition decks, including numbers every ML engineer should know and landmark papers.

**Everywhere**

- Desktop apps for macOS and Windows, and apps for Android phones and tablets, iPhone and iPad.
- XP, levels, streaks, daily goals, 34 achievements, and Aimi, a friendly robot guide.
- Light and dark themes. Your progress stays on your device, with export and import from Settings.
