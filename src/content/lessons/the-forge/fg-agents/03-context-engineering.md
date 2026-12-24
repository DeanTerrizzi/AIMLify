---
id: context-engineering
title: Context Engineering
summary: An agent can only reason about what's in its context window, and that window is a scarce, decaying resource. What to put in, what to leave out, and four strategies for long tasks: write, select, compress and isolate.
minutes: 22
xp: 85
tags: agents, context engineering, memory, long context
added: 0.5.0
---

Prompt engineering is about wording one request well. **Context engineering** is about deciding, at every step of a long task, *which* information the model sees. For agents that run for dozens of steps, it's often the difference between success and failure.

## Context is a budget

Everything the model uses must be in its context window: the system prompt, tool definitions, examples, memories, retrieved documents, the conversation, and every tool call and result so far. Three things make that window scarce:

- **It's finite.** Long tasks overflow even very large windows.
- **It costs money and time.** Every call re-reads the whole context, so a bloated history makes every later step slower and more expensive.
- **Quality decays with length.** Models use information less reliably as contexts grow, especially in the middle of a long context, and irrelevant material distracts them. More context isn't automatically better.

The goal is the **smallest set of high-signal tokens** that lets the model take the next step well.

## What goes in

- **Instructions** at the right level: specific enough to guide, general enough to cover cases you didn't predict. Clear sections (background, rules, tools, output format) help.
- **Tools**, with descriptions that don't overlap. If you can't say which of two tools to use in a situation, the model can't either.
- **A few well-chosen examples**: diverse and canonical, rather than a long list of edge cases.
- **The right knowledge, at the right time** (see *select* below).

## Four strategies for long tasks

**1. Write: save it outside the window.** Give the agent somewhere to keep notes: a scratchpad, a to-do list, a progress file. A coding agent that writes "done: parser and tests; next: error messages" can pick up after its context has been cleared, much as a person keeps a lab notebook. Long-term **memory** works the same way, saving facts about the user or the project to read back in later sessions.

**2. Select: fetch it just in time.** Rather than pasting everything up front, give the agent tools to find what it needs when it needs it: search, file reading, memory lookup. Keep lightweight references (file paths, URLs, ids) in context, and load the content on demand. Choose which *tools* to show for the current step, too.

**3. Compress: summarise and trim.** When the history grows long, **compact** it: replace old turns with a summary that keeps the decisions, open problems and key facts, and drops the noise. Trim bulky tool results once they've been used, for example keeping only "ran tests: 3 failures in test_parser.py" from a long log. Compaction loses detail, so tune what the summary keeps by checking what the agent needs later.

**4. Isolate: split the work.** Give a sub-task to a **sub-agent** with its own fresh context window. It can read fifty files and return a one-paragraph answer, so the main agent's context only grows by a paragraph. It's the main reason multi-agent designs help on research-style tasks.

## Memory

People distinguish kinds of memory, and the distinction is useful for agents too:

- **Episodic**: what happened ("last week the user asked for a refund").
- **Semantic**: facts ("the user is vegetarian", "the project uses PostgreSQL").
- **Procedural**: how to do things (instructions, learned rules: "always run the linter before committing").

The hard parts are deciding **what to save** (not everything), **when to retrieve** it, keeping it **up to date** (facts change), and **privacy**: users should be able to see and delete what's remembered about them.

:::callout tip Context engineering and caching
Provider-side prompt caching rewards a stable prefix. Keep the system prompt and tool definitions fixed at the start, append new turns at the end, and compact rarely and deliberately. Rewriting the start of the context on every step throws the cache away.
:::

:::exercise
id: agents-build-context
title: Packing a context window
--- prompt
Write `build_context(system, history, documents, budget, tokens)`. `tokens(text)` returns a text's length in tokens. `history` is a list of message strings, oldest first; `documents` is a list of `(score, text)` pairs. Return a list of strings in this order:

1. `system`, which is always included;
2. as many of the **most recent** history messages as fit, in chronological order. If any older messages had to be dropped, put a note `"[N earlier messages omitted]"` before them, where N is how many were dropped (the note counts towards the budget too);
3. then documents in order of **decreasing score**, skipping any that don't fit, until nothing else fits.

The total tokens of the returned strings must not exceed `budget`. Reserve room for the note whenever messages are dropped.
--- starter
def build_context(system, history, documents, budget, tokens):
    return [system] + history + [text for _, text in documents]
--- solution
def build_context(system, history, documents, budget, tokens):
    used = tokens(system)
    kept = []
    for i in range(len(history) - 1, -1, -1):
        dropped = i
        note_cost = tokens(f"[{dropped} earlier messages omitted]") if dropped else 0
        cost = tokens(history[i])
        if used + cost + note_cost > budget:
            break
        kept.insert(0, history[i])
        used += cost
    dropped = len(history) - len(kept)
    out = [system]
    if dropped:
        note = f"[{dropped} earlier messages omitted]"
        out.append(note)
        used += tokens(note)
    out.extend(kept)
    for score, text in sorted(documents, key=lambda d: -d[0]):
        if used + tokens(text) <= budget:
            out.append(text)
            used += tokens(text)
    return out
--- tests
tokens = lambda text: len(text.split())
system = "you are a careful assistant"
history = ["m1 a b c", "m2 d e f", "m3 g h i", "m4 j k l"]
docs = [(0.2, "doc low x"), (0.9, "doc high relevant passage"), (0.5, "doc mid y")]
out = build_context(system, history, docs, 100, tokens)
assert out == [system] + history + ["doc high relevant passage", "doc mid y", "doc low x"], f"With room for everything, keep it all, documents by score: {out}"
out = build_context(system, history, docs, 17, tokens)
assert out[0] == system, "The system prompt always comes first"
assert out[1] == "[2 earlier messages omitted]" and out[2:4] == ["m3 g h i", "m4 j k l"], f"Keep the most recent messages and note how many were dropped: {out}"
assert sum(tokens(t) for t in out) <= 17, "Never exceed the budget"
out = build_context(system, history, docs, 24, tokens)
assert "doc high relevant passage" not in out and "doc mid y" in out, f"Skip a document that doesn't fit and try the next one: {out}"
out = build_context(system, ["only message here"], [], 8, tokens)
assert out == [system, "only message here"], "No note when nothing was dropped"
out = build_context(system, [], [(0.9, "a b c d e"), (0.5, "f g h i j")], 12, tokens)
assert out == [system, "a b c d e"], f"Each document fits on its own, but together they'd go over the budget: {out}"
--- hint
Walk the history backwards, keeping each message while it fits *together with* the note you'd need for the messages that would still be dropped. Then add the note (if anything was dropped), the kept messages, and finally the documents sorted by score, checking the budget for each.
:::

:::quiz
Q: Why isn't it best to give an agent as much context as possible?
+ Cost and latency grow with every token, and models use information less reliably as contexts get long and noisy
- Models refuse prompts over a certain length
- Context windows are always too small to matter
- Extra context is ignored, so it does no harm
E: The aim is the smallest set of high-signal tokens for the next step.

Q: A coding agent has to read 40 files to answer one question about the codebase. Which strategy keeps the main agent's context small?
+ Isolate: give the question to a sub-agent and get back a short answer
- Write: save all 40 files to a notes file
- Paste all 40 files into the main context
- Shorten the system prompt
E: The sub-agent's context absorbs the reading; the main agent receives only the result.

Q: What should a good compaction summary keep?
+ Decisions made, open problems and key facts needed for the next steps
- The full text of every tool result
- Only the user's first message
- Nothing: start fresh each time
E: Compaction trades detail for space, so keep what later steps depend on.

Q: "The user is vegetarian" is which kind of memory?
+ Semantic
- Episodic
- Procedural
E: Semantic memory holds facts; episodic memory records events; procedural memory holds how to do things.
:::
