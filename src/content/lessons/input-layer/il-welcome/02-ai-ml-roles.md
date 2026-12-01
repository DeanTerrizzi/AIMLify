---
id: ai-ml-roles
title: The People Who Build AI
summary: ML engineers, AI engineers, infrastructure engineers, research scientists and data scientists. What each does all day, and what each gets interviewed on.
minutes: 13
xp: 50
tags: careers, roles, orientation
---

"Works in AI" covers jobs as different as tuning GPU kernels and running A/B tests on a checkout page. Knowing the roles helps you choose what to study first, and it helps you read job postings, because titles vary a lot between companies.

## The five main roles

| Role | Core question | Typical day | Strongest skills |
|---|---|---|---|
| **ML Engineer** | How do we turn data into a model that works in production? | Building features and training pipelines, evaluating models, deploying and monitoring them | Python, ML fundamentals, evaluation, software engineering |
| **AI Engineer** | How do we build a reliable product on top of a large model? | Prompting, retrieval (RAG), agents, writing evals, managing cost and latency | APIs, LLM behaviour, evals, product sense |
| **ML Infrastructure Engineer** | How do we train and serve models fast and cheaply? | GPU clusters, distributed training, inference servers, quantisation | Systems, performance, distributed computing |
| **Research Scientist / Research Engineer** | What new method works better, and why? | Running experiments, reading and writing papers, building research code | Deep maths, experimental rigour, fast prototyping |
| **Data Scientist** | What does the data say, and what should we do about it? | Analysis, experiments, forecasting, dashboards, modelling | Statistics, SQL, experimentation, communication |

These are clusters, not boxes. At a startup one person may do all five. At a large company "ML engineer" might mean mostly infrastructure work in one team and mostly modelling in another. Read the job description, not the title.

:::callout note Where AIMLify puts the emphasis
This app is aimed first at software engineers moving into **ML and AI engineering**, with research a strong second. The Forge track is the engineering core; Latent Space takes you into research territory.
:::

## ML Engineer

ML engineers own the path from raw data to a model serving real traffic. They decide how to frame the problem, which data and features to use and how to validate the model honestly, then make it run reliably at scale. Interviews usually combine:

- coding (data structures and algorithms, plus implementing ML pieces from scratch);
- ML breadth (bias–variance, regularisation, metrics, model choice);
- **ML system design** ("design a feed-ranking system");
- behavioural questions about projects you've shipped.

## AI Engineer

The fastest-growing title of the last few years. AI engineers build products on top of foundation models: assistants, search, coding tools, document workflows. The hard parts are reliability and evaluation. Language models are probabilistic, so the job is engineering systems that behave well anyway: retrieval to ground answers, tool use, guardrails and above all **evals** that measure quality. Interviews mix software engineering with LLM-specific design questions.

## ML Infrastructure Engineer

Training a large model can tie up thousands of GPUs for weeks; serving it to millions of users costs real money every second. Infrastructure engineers make that efficient: data loaders that keep GPUs fed, parallelism strategies, inference servers with batching and KV caches, kernel optimisation. Expect systems design, performance questions and lots of napkin maths: how much memory, how many FLOPs, how many GPUs.

## Research Scientist and Research Engineer

Research scientists invent and test new methods: architectures, training recipes, alignment techniques. Research engineers turn ideas into working, scalable experiments. The two roles blur at many labs. Many research-scientist postings ask for a PhD or an equivalent publication record; research-engineer roles weigh engineering ability more. Interviews include deep ML theory, implementation from scratch, and often a presentation of your past research.

## Data Scientist

Data scientists answer questions with data: did the new feature increase retention, which customers will churn, how much inventory do we need? The toolkit is statistics, SQL, experiments and clear communication, with ML when it earns its keep. Interviews lean on probability, statistics, A/B testing, SQL and product cases.

:::callout interview Interview insight
Interviewers often ask "why this role, and not research or data science?" A crisp answer that shows you understand the difference ("I like owning a model end to end in production more than publishing") lands much better than "I love AI".
:::

## What they all share

Whatever the title, the same foundations keep showing up:

- **Python and NumPy fluency**, and comfort reading other people's code;
- **probability, statistics and linear algebra**, at least at the level of this app's Input Layer;
- **honest evaluation**: knowing when a result is real;
- **communication**: explaining trade-offs to people who don't share your background.

That's why every path through AIMLify starts in the same place.

:::quiz
Q: A team needs someone to cut the cost of serving its chatbot by batching requests and quantising the model. Which role fits best?
- Data Scientist
+ ML Infrastructure Engineer
- Research Scientist
E: Serving efficiency (batching, quantisation, GPU use) is the core of ML infrastructure work.

Q: Which skill does the AI Engineer role lean on most heavily, according to this lesson?
- Writing CUDA kernels
- Proving generalisation bounds
+ Evaluating and improving the reliability of systems built on large models
- Designing database schemas
E: AI engineers build on foundation models, and evals are how they measure and improve reliability.

Q: Two job postings are both titled "ML Engineer". What should you do?
- Assume they are the same job
+ Read the descriptions, since the same title can mean very different work
- Apply to whichever pays more
E: Titles vary widely between companies. The description tells you what the job actually is.

Q: Which topics appear in interviews for almost every one of these roles? (Select all that apply.)
+ Probability and statistics
+ Coding in Python
- Writing GPU assembly
+ Explaining your reasoning clearly
E: Low-level GPU work is specialised; the shared foundations are coding, statistics and clear communication.
:::
