---
id: ai-engineering-agents
title: AI Engineering & Agents
description: Context, retrieval, tools, agents, fine-tuning and running LLM apps in production.
icon: Bot
---

Q: Context engineering
A: Deciding what goes into the model's context on each call: instructions, retrieved documents, tool results, memory and examples. Most quality problems in LLM apps are context problems.

Q: Chunking for retrieval
A: Split documents into passages small enough to be specific but large enough to make sense alone, often with some overlap and with their titles or headings attached.

Q: Re-ranking
A: Retrieve many candidates cheaply, then score the top ones with a slower, more accurate model such as a cross-encoder or an LLM. Often the cheapest big gain in RAG quality.

Q: Writing tool definitions
A: A tool's name, description and parameter schema are prompts too. Say what it does, when to use it and what each argument means, with examples; vague descriptions cause wrong calls.

Q: The ReAct pattern
A: Alternate reasoning ("I should look up the order"), actions (tool calls) and observations (their results), so the model plans from real evidence instead of guessing.

Q: Workflows versus agents
A: Workflows run LLM calls along fixed code paths: predictable and easy to test. Agents let the model choose its next step: flexible but harder to control. Start with the simplest design that works.

Q: pass@k versus pass^k
A: pass@k: at least one of $k$ attempts succeeds, which matters when you can check answers. pass^k: all $k$ attempts succeed, which measures the reliability users actually experience.

Q: Common agent failures
A: Looping, giving up early, inventing tool results or arguments, losing track of the goal in long contexts, and obeying injected instructions. Cap the steps, validate every call and log everything.

Q: Memory in agents
A: Short-term memory is the context window; long-term memory stores facts or summaries outside it and retrieves them when relevant. Stale or wrong memories need a way to be corrected.

Q: Evaluating an LLM app
A: A versioned set of realistic inputs with expected properties, automatic checks (exact, programmatic or LLM-judged), human review of samples, and results tracked for every release.

Q: LoRA
A: Freeze the pretrained weights and learn a low-rank update $\Delta W = BA$ with rank $r$ far below the matrix dimensions. It trains a tiny fraction of the parameters, and adapters can be swapped per task.

Q: QLoRA
A: LoRA on top of a base model quantised to 4 bits, so fine-tuning a large model fits on a single GPU with little loss in quality.

Q: Fine-tuning data quality
A: A few thousand clean, varied, consistent examples often beat many noisy ones. Check for duplicates, contradictions and any overlap with your evaluation data.

Q: Catastrophic forgetting
A: Fine-tuning on a narrow task erodes general abilities. Low learning rates, LoRA, mixing in general data and evaluating broadly all limit it.

Q: When fine-tuning helps, and when it doesn't
A: It helps with consistent formats, style, tone and narrow skills, and lets a smaller, cheaper model do the job. It's a poor way to add fresh facts; use retrieval for knowledge.

Q: Semantic caching
A: Reuse a stored answer when a new request's embedding is close enough to an earlier one's. It cuts cost and latency, but a loose threshold returns wrong answers to subtly different questions.

Q: Model routing
A: Send easy requests to a small, cheap model and hard ones to a large model, using rules or a classifier, and monitor quality on each route.

Q: Retries and rate limits
A: Retry transient errors with exponential backoff and random jitter, cap the attempts, and make requests idempotent so a retry can't repeat an action.

Q: Observability for LLM apps
A: Trace every request: the prompt, retrieved context, tool calls, outputs, tokens, latency and cost, linked to user feedback. Without traces, failures can't be debugged.

Q: Shadow testing a new prompt or model
A: Run the new version on live traffic without showing its outputs to users, and compare it with the current one before switching over.
