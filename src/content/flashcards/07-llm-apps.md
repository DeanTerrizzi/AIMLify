---
id: llm-apps
title: LLM Apps & Agents
description: Prompting, retrieval, tools, evaluation and security for AI engineers.
icon: Bot
---

Q: Prompting, RAG or fine-tuning: when is each the right lever?
A: Prompting first. RAG when the model needs knowledge it lacks or that changes (with citations). Fine-tuning for consistent format, style or behaviour, or to shrink a prompt, not for adding facts.

Q: The RAG pipeline
A: Chunk documents, embed them, index them; at query time retrieve the top chunks (often hybrid keyword plus dense search, then re-rank) and put them in the prompt with instructions to answer from them and cite.

Q: BM25 versus dense retrieval
A: BM25 matches exact terms, which is great for names, codes and rare words. Dense embeddings match meaning and paraphrases. Hybrid search combines both, for example with reciprocal rank fusion.

Q: Bi-encoder versus cross-encoder
A: A bi-encoder embeds queries and documents separately: fast and indexable, used for retrieval. A cross-encoder reads the pair together: more accurate but slow, used to re-rank the top results.

Q: Approximate nearest-neighbour indexes
A: IVF clusters vectors and searches only the nearest clusters; HNSW navigates a layered proximity graph; product quantisation compresses vectors. All trade a little recall for big speed and memory savings.

Q: How to get reliably structured output
A: Constrained decoding against a JSON schema or grammar guarantees valid syntax, unless the token limit cuts the output off. Still validate the content, and retry or repair on failure.

Q: The agent loop
A: The model chooses an action (a tool call), the system executes it and returns the result, and the loop repeats until the model answers. Add step budgets, timeouts and logging.

Q: Prompt injection
A: Untrusted text (user input, web pages, emails, tool output) containing instructions that hijack the model. Defend with least privilege, treating content as data, human confirmation for risky actions, and classifiers.

Q: The golden dataset
A: A curated set of realistic inputs with expected outputs or grading criteria, run on every change. It's the foundation of LLM application evaluation.

Q: Biases of LLM-as-judge
A: Position bias, preference for longer answers, and self-preference. Mitigate with swapped orders, rubrics, reference answers and calibration against human labels.

Q: Exact match versus token F1 for QA
A: Exact match requires the normalised strings to be identical; token F1 gives partial credit for word overlap. Both are cheap but miss correct paraphrases.

Q: Prompt caching
A: Reusing the processed state of a repeated prompt prefix to cut cost and time to first token. Put static content first and variable content last.

Q: Time to first token versus tokens per second
A: TTFT is dominated by prefill (processing the prompt); throughput by decode speed. Streaming makes long answers feel fast even when total time is unchanged.

Q: Guardrails
A: Checks around the model: input filters, output validators, policy classifiers, restricted tool scopes and fallbacks. They catch failures the model itself won't.

Q: The main reasons a RAG system answers wrongly
A: The right chunk wasn't retrieved (chunking, embeddings, query phrasing), it was retrieved but ignored, or the question needs reasoning across many chunks. Evaluate retrieval and generation separately.
