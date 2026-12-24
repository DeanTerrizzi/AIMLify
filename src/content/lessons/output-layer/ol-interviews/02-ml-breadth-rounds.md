---
id: ml-breadth-rounds
title: ML Breadth, Depth and Project Deep Dives
summary: How ML knowledge rounds work, the questions that come up again and again (fundamentals, deep learning, LLMs and statistics), a structure for strong answers, and how to survive a deep dive on your own project.
minutes: 18
xp: 55
tags: interviews, ml fundamentals, llms, careers
---

The ML knowledge round checks that you understand the tools you'd use every day: not just definitions, but **when** and **why** things work, and what to do when they don't. It usually moves from quick breadth questions to a deep drill into one area, and often includes a deep dive on a project from your resume.

## The format

- **Breadth**: rapid questions across fundamentals: "What's the bias–variance trade-off?", "How does dropout work?", "When would you use precision–recall instead of ROC?".
- **Depth**: the interviewer picks one topic, often one you mentioned, and keeps asking "why?" until you reach the edge of your knowledge. That's deliberate: they're measuring where your understanding stops.
- **Project deep dive**: you walk through a project, and they probe every decision.

## Questions that come up again and again

**Fundamentals**: bias and variance; overfitting and its remedies; L1 versus L2 regularisation; cross-validation and leakage; class imbalance; choosing metrics; gradient descent and its variants; how trees, boosting and random forests differ; feature engineering for tabular data.

**Deep learning**: backpropagation; vanishing and exploding gradients; initialisation; batch versus layer normalisation; dropout; optimisers such as Adam and weight decay; learning-rate schedules; CNNs, RNNs and transformers; overfitting a single batch as a debugging step.

**Transformers and LLMs**: self-attention and its quadratic cost; why the scores are scaled; positional encodings; the KV cache; tokenisation quirks; pretraining versus SFT versus RLHF or DPO; RAG versus fine-tuning; hallucination and how to reduce it; how to evaluate an LLM application; decoding settings.

**Statistics and experiments**: Bayes' rule; p-values and confidence intervals; A/B test design and pitfalls; sample size; correlation versus causation.

The Latent Space and Forge tracks cover all of these, and the flashcard decks are built for rapid recall.

## A structure for strong answers

1. **Define** it in a sentence.
2. **Give the intuition**, ideally with a concrete example.
3. **Add the maths** if it helps, or if asked.
4. **State the trade-offs** and when you would or wouldn't use it.
5. **Connect to practice**: how you'd detect the problem, or what you saw in a real project.

For example, "How would you handle class imbalance?" A strong answer: first confirm the metric matches the business goal (precision–recall or cost-weighted, not accuracy); try class weights or resampling; tune the decision threshold on validation data; check calibration if probabilities are used downstream; and consider collecting more positive examples. Then mention you'd compare against a baseline that predicts the majority class.

## When you don't know

Say what you do know, reason towards the rest out loud, and be explicit about uncertainty: "I haven't used that, but I'd expect…". Interviewers respect honest reasoning; confident wrong answers cost far more than "I'm not sure".

## The project deep dive

Pick your two strongest projects and prepare to discuss:

- **The problem** and why it mattered, in one or two sentences.
- **Data**: where it came from, its problems, how you split it, how you avoided leakage.
- **Baseline and metric**: what you compared against and why that metric.
- **Decisions**: model choices, what you tried that failed, and why.
- **Results and impact**: numbers, with uncertainty.
- **Hindsight**: what you'd do differently with more time or data.

If you can't explain a line on your resume in depth, remove it: interviewers will find it.

:::quiz
Q: In a depth round, the interviewer keeps asking "why?" until you can't answer. What does this usually mean?
+ They're finding the edge of your knowledge
- You've failed the interview, and they're being polite
- The interviewer didn't understand your answer
E: It's by design, not an attempt to catch you out. Everyone hits a limit; staying calm and reasoning aloud is what scores well.

Q: What's the best response to a question you don't know the answer to?
+ Share what you do know, and reason aloud from there
- Make up a confident answer, because hesitating costs more points than being wrong
- Refuse to answer
E: Honest reasoning earns credit; confident mistakes lose trust. Be open about what you're unsure of.

Q: Which items should you prepare for a project deep dive? (Select all that apply.)
+ How you split the data and avoided leakage
+ The baseline you compared against and why you chose your metric
- The exact number of lines of code you wrote
E: Interviewers probe decisions, evaluation and lessons learned.

Q: When handling class imbalance, what should you check before anything else?
+ That the metric reflects the real goal
- That the model has enough layers to learn both classes
- That the data is shuffled alphabetically
E: With 1% positives, 99% accuracy can mean the model does nothing useful.
:::
