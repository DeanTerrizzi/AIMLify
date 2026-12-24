---
id: ask-the-docs
title: Ask the Docs
tagline: Build a retrieval-augmented question-answering system over AIMLify's own lessons, and prove how well it works with a real evaluation.
icon: FileSearch
gradient: from-sky-400 to-indigo-500
hours: 6
roles: ai-engineer, ml-engineer, data-scientist
repo: ask-the-docs
added: 0.2.0
notebook: ask-the-docs-llm
notebook_blurb: Put a free open-source language model behind your retriever, running on a free GPU, and measure whether its answers can be trusted: citations, refusals and how much the passages support.
---
Retrieval-augmented generation (RAG) is one of the most common ways companies put LLMs to work: find the right passages in your own documents, then answer from them. The part that decides whether it works is **retrieval**, and the part that separates professionals from tutorials is **evaluation**. This project is about both, using a real corpus: the 116 lessons AIMLify launched with.

You'll build:

- a cleaning and chunking pipeline that turns Markdown full of quizzes, widgets and code into searchable passages;
- **BM25** keyword search with an inverted index;
- **dense retrieval** with TF-IDF vectors compressed by an SVD (latent semantic analysis), behind an interface any neural embedding model can plug into;
- **hybrid retrieval** with reciprocal rank fusion;
- an evaluation harness on **145 labelled questions**, split into direct and paraphrased ones, measuring hit rate and MRR;
- grounded answers that quote their sources and **refuse questions the documents can't answer**;
- a report with a comparison table, a chart and a failure analysis.

**Why it impresses.** "How would you evaluate a RAG system?" is a common AI-engineer interview question, and it's much easier to answer well with results of your own. You'll have numbers, a labelled dataset, a list of real failures and an explanation of each, plus a measured trade-off between answering too much and refusing too much.

The exported repository also includes `generate.py`, an optional extra that has an LLM write fluent answers from your retrieved, cited passages. It works with any OpenAI-compatible endpoint, including a free local model. At the end there's also an optional Colab notebook that runs a free open-source model on a GPU and measures how far its answers can be trusted.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what does the system do, over which documents, and what's the headline result?
:::

:::writeup
id: design
title: Design decisions
words: 80
--- prompt
Explain two or three choices and their trade-offs: chunk size and overlap, why you index the title and heading with each chunk, BM25 versus dense versus hybrid, and how the abstention threshold balances refusing off-topic questions against wrongly refusing real ones.
:::

:::writeup
id: results
title: What the evaluation shows
words: 60
--- prompt
Interpret your report. Where does keyword search win, where does hybrid help, and **why**? Are the gaps large enough to trust, given how few questions they rest on? Pick two of the misses listed in `results/report.md` and explain what went wrong. Is it vocabulary mismatch, a missing lesson, or a question that's genuinely ambiguous?
:::

:::writeup
id: next
title: What I'd do next
words: 25
--- prompt
What would most improve it? For example: a neural embedding model, a cross-encoder reranker, query rewriting, smarter chunking, an LLM to write the answers, or more labelled questions.
:::
