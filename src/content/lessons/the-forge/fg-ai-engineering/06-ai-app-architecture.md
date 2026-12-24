---
id: ai-app-architecture
title: Architecture of an AI Application
summary: Grow an AI product from one model call to a robust system. Context construction, guardrails, routers and gateways, caching, observability and feedback, and the latency and reliability engineering around them.
minutes: 22
xp: 85
tags: ai engineering, architecture, caching, guardrails, observability
added: 0.5.0
---

Every AI application starts the same way: send the user's query to a model, return the response. Production systems add components around that call, one at a time, each solving a specific problem. Knowing what each component is for, and adding it only when you need it, is most of AI application architecture. The steps below follow the order in the last chapter of Chip Huyen's *AI Engineering*, which goes deeper into each one.

## 1. Context construction

The model can only use what's in its context. The first component gathers it: retrieved documents (RAG), results of tool calls, conversation history, user profile and preferences. This is usually where quality is won or lost. It's covered in depth in the RAG and context-engineering lessons.

## 2. Guardrails

Guardrails sit on both sides of the model:

- **Input guardrails**: detect and redact personal data before it leaves your network, screen for prompt-injection patterns, keep conversations on topic, and enforce size limits.
- **Output guardrails**: validate the format (does the JSON match the schema?), check policies (toxicity, unsafe advice, leaked personal data), and check facts against sources where possible.

When an output fails a check, the options are to **retry** (perhaps with the error message added to the prompt), **fall back** to a safer response, or **escalate** to a human. Every guardrail adds latency, so streaming and output checks pull against each other. A common compromise is to check in chunks as text streams.

## 3. Routers and gateways

- A **router** sends each request to the right place: an intent classifier picks a specialised pipeline (FAQ, account actions, technical support), or a difficulty estimate picks a cheap or a strong model.
- A **model gateway** gives the whole organisation one interface to many model providers. It holds the API keys, applies rate limits and budgets, retries and falls back across providers, and logs every call for cost tracking and audits.

## 4. Caching

- **Exact caching**: hash the full prompt and reuse the stored response. It's safe and simple, but hit rates are low for free text.
- **Semantic caching**: embed the query and reuse the response of a previous query whose embedding is similar enough. Hit rates go up, but so does risk: "cancel my order" and "don't cancel my order" can be close in embedding space. Use a strict threshold, scope the cache per user or tenant where answers are personal, and give entries an expiry.
- **Prompt (prefix) caching**: many providers reuse the computation for a long, *identical* prompt prefix, such as a big system prompt or document, across requests, at a discount and with a lower time to first token. Put stable content first and variable content last to benefit.

## 5. Agents and write actions

When the system can *act* (send, buy, book, delete), add approval steps for consequential actions, idempotency so retries don't double-charge, and audit logs. Agents get their own module.

## 6. Observability and feedback

You can't improve what you can't see.

- **Tracing**: record every step of every request: inputs, outputs, retrieved documents, tool calls, model and prompt versions, tokens, latency and cost. When a user reports a bad answer, you should be able to replay exactly what happened.
- **Metrics**: latency percentiles (TTFT and total), error and fallback rates, guardrail trigger rates, cost per request and per user, cache hit rates.
- **User feedback**: explicit signals (thumbs up or down, ratings) are sparse and biased towards strong feelings. Implicit signals are plentiful: regenerating a response, editing it, copying it, abandoning the conversation. Feed both into your evaluation sets.

## Latency and reliability engineering

- **Stream** tokens so users see progress immediately; time to first token matters more to perceived speed than total time.
- **Parallelise** independent steps, such as retrieval from several sources or independent tool calls.
- **Use small models for sub-steps** such as routing, query rewriting and classification.
- **Set timeouts** on every external call; **retry with exponential backoff** and jitter on transient errors and rate limits; **fall back** to another model or provider; use **circuit breakers** to stop hammering a failing dependency.

:::callout interview Designing an AI feature
Walk up the stack in order: start with a single model call and an evaluation set; add context construction for quality; guardrails for safety and format; routing and caching for cost and latency; tracing and feedback from day one. Justify each component with the failure it prevents.
:::

:::exercise
id: aie-semantic-cache
title: A semantic cache with LRU eviction
--- prompt
Write a class `SemanticCache(threshold, capacity)`:

- `put(embedding, response)` stores a response under a query embedding (a NumPy vector). If the cache then holds more than `capacity` entries, evict the **least recently used** one.
- `get(embedding)` finds the stored entry with the highest cosine similarity to `embedding`. If that similarity is at least `threshold`, it returns the stored response and marks the entry as recently used; otherwise it returns `None`.
--- starter
import numpy as np

class SemanticCache:
    def __init__(self, threshold, capacity):
        self.entries = []

    def put(self, embedding, response):
        self.entries.append((embedding, response))

    def get(self, embedding):
        for e, r in self.entries:
            if np.array_equal(e, embedding):
                return r
        return None
--- solution
import numpy as np

class SemanticCache:
    def __init__(self, threshold, capacity):
        self.threshold = threshold
        self.capacity = capacity
        self.entries = []  # least recently used first

    def put(self, embedding, response):
        v = np.asarray(embedding, dtype=float)
        self.entries.append((v / np.linalg.norm(v), response))
        if len(self.entries) > self.capacity:
            self.entries.pop(0)

    def get(self, embedding):
        if not self.entries:
            return None
        q = np.asarray(embedding, dtype=float)
        q = q / np.linalg.norm(q)
        sims = [float(e @ q) for e, _ in self.entries]
        best = int(np.argmax(sims))
        if sims[best] < self.threshold:
            return None
        entry = self.entries.pop(best)
        self.entries.append(entry)
        return entry[1]
--- tests
import numpy as np
c = SemanticCache(threshold=0.95, capacity=2)
c.put(np.array([1.0, 0.0, 0.0]), "refund policy")
assert c.get(np.array([0.99, 0.05, 0.0])) == "refund policy", "A near-identical query should hit the cache"
assert c.get(np.array([2.0, 0.1, 0.0])) == "refund policy", "Cosine similarity ignores the vector's length"
assert c.get(np.array([0.7, 0.7, 0.0])) is None, "Similarity about 0.71 is below the threshold: miss"
c.put(np.array([0.0, 1.0, 0.0]), "shipping times")
c.get(np.array([1.0, 0.0, 0.0]))
c.put(np.array([0.0, 0.0, 1.0]), "opening hours")
assert c.get(np.array([1.0, 0.0, 0.0])) == "refund policy", "Recently used entries should survive eviction"
assert c.get(np.array([0.0, 1.0, 0.0])) is None, "The least recently used entry should have been evicted"
assert c.get(np.array([0.0, 0.0, 1.0])) == "opening hours"
lengths = SemanticCache(threshold=0.95, capacity=2)
lengths.put(np.array([0.0, 2.0, 0.0]), "a long vector")
assert lengths.get(np.array([0.0, 1.4, 1.4])) is None, "The similarity is 0.71 whatever the lengths: divide both vectors by their norms"
--- hint
Store unit vectors so cosine similarity is a dot product. Keep the entries in a list ordered from least to most recently used: `put` appends and pops index 0 when over capacity; a successful `get` moves the entry to the end.
:::

:::quiz
Q: Why can a semantic cache be dangerous for a banking assistant?
+ Opposite requests can have very similar embeddings
- Caches always return stale prices, which customers rely on
- Embeddings can't be stored securely, as they reveal the text
- It makes responses slower
E: "Cancel my payment" and "don't cancel my payment" look almost the same to an embedding model. Use a strict threshold, scope the cache per user, and exclude actions and personal answers.

Q: How do you get the most benefit from provider-side prompt caching?
+ Put long, stable content (system prompt, reference documents) first and the variable parts last
- Put the user's question first
- Randomise the order of instructions
- Keep prompts as short as possible, whatever their content
E: Prefix caching only reuses an identical prefix, so stable content must come first.

Q: Which signal is an implicit form of user feedback?
+ The user regenerates the answer or heavily edits it
- A thumbs-down button
- A five-star rating
- A support ticket complaining about the answer
E: Implicit signals come from behaviour; they're plentiful but noisier than explicit ratings.

Q: A model provider starts returning rate-limit errors during a traffic spike. Which combination handles it best?
+ Wait longer between retries, and have a fallback
- Retry immediately, in a tight loop, until a request succeeds
- Return an error to every user until the traffic drops
- Cache every possible answer in advance, so no calls are needed
E: Exponential backoff with jitter avoids hammering the provider, and falling back to another model or provider keeps the product working.
:::
