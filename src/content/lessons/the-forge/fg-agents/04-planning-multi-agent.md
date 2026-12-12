---
id: planning-multi-agent
title: Planning and Multi-Agent Systems
summary: How agents break big tasks down, and when several agents beat one. Plan-and-execute, replanning, reflection, task graphs and parallelism, orchestrators and workers, handoffs, and the real costs of multi-agent designs.
minutes: 22
xp: 85
tags: agents, planning, multi-agent, orchestration
added: 0.5.0
---

A single loop of "think, act, observe" works for short tasks. Longer ones go better when the agent **plans**: breaks the goal into steps, tracks progress, and adjusts when reality disagrees with the plan. Some tasks go better still when the work is split across **several agents**.

## Ways to plan

- **Interleaved (ReAct-style)**: decide only the next action, reasoning briefly before each. It adapts easily, but can wander on long tasks.
- **Plan-then-execute**: write the whole plan first, then carry it out step by step. It's easier to review (a human can approve the plan) and cheaper (the steps can run on a smaller model), but brittle when something unexpected happens.
- **Plan, execute, replan**: the practical middle ground. Write a plan, execute, and revise the remaining steps whenever an observation invalidates them. Keeping the plan in a visible to-do list helps the model, and the user, track progress.

## Reflection and verification

Models are often better at **checking** work than producing it first time. Common patterns:

- **Self-critique**: after drafting, the agent reviews its output against the requirements and revises.
- **External verification**: run the tests, execute the query, validate the schema. Real signals beat self-assessment, so prefer them whenever they exist.
- **Generate several, pick one**: sample several candidate solutions and let a verifier choose. It's the same idea as self-consistency and best-of-n, applied to whole plans or programs.

## Tasks as a graph

Many plans aren't a straight line. "Research three competitors, then write a comparison" has three independent research steps and one step that depends on all of them. Writing the plan as a **directed acyclic graph** (tasks plus dependencies) makes the parallelism explicit. A topological sort gives a valid order, and grouping tasks into *waves* (everything whose dependencies are done) shows what can run at once. With parallel workers, the total time is set by the **critical path**: the longest chain of dependent steps.

## Multi-agent patterns

- **Orchestrator and workers**: a lead agent plans, spawns sub-agents for independent sub-tasks (often in parallel), and combines their results. It suits broad research: each worker explores one direction in its own context window and returns a compact answer.
- **Handoffs**: a triage agent passes the conversation to a specialist (billing, technical support, sales), each with its own instructions and tools.
- **Critic and generator**: one agent drafts, another reviews against criteria, and they iterate.
- **Debate**: agents argue opposing positions and a judge decides. It's mostly a research technique so far.

## What multi-agent costs

Several agents aren't automatically better than one.

- **Tokens multiply.** Each agent has its own context, and coordinating them adds messages. Multi-agent research systems can use many times the tokens of a single agent, so they pay off only for valuable, broad tasks.
- **Coordination is hard.** Workers duplicate effort, misunderstand vague instructions, or make conflicting decisions. Give each worker a clear objective, output format, tool list and stopping rule.
- **Errors compound** across agents, as they do across steps.
- **Shared state is tricky.** For tasks where every decision depends on every other (most coding, for example), splitting the work can do more harm than good.

A good rule: **start with one agent**, measure where it fails, and split only where the failure is about context size or parallel breadth.

:::exercise
id: agents-plan-waves
title: Scheduling a task graph in waves
--- prompt
A plan is a dict `deps` mapping each task to the list of tasks it depends on. Write two functions:

- `waves(deps)` returns a list of waves. Each wave is a sorted list of the tasks whose dependencies all appear in earlier waves. Raise `ValueError` if the dependencies contain a cycle.
- `critical_path(deps, duration)` returns the total time to finish every task with unlimited parallel workers, where `duration[task]` is each task's length: the longest sum of durations along any chain of dependencies.
--- starter
def waves(deps):
    return [sorted(deps)]


def critical_path(deps, duration):
    return sum(duration.values())
--- solution
def waves(deps):
    done, out = set(), []
    remaining = set(deps)
    while remaining:
        ready = sorted(t for t in remaining if all(d in done for d in deps[t]))
        if not ready:
            raise ValueError("cycle in task dependencies")
        out.append(ready)
        done.update(ready)
        remaining.difference_update(ready)
    return out


def critical_path(deps, duration):
    finish = {}
    for wave in waves(deps):
        for t in wave:
            finish[t] = duration[t] + max((finish[d] for d in deps[t]), default=0)
    return max(finish.values(), default=0)
--- tests
deps = {
    "research_a": [], "research_b": [], "research_c": [],
    "outline": ["research_a", "research_b", "research_c"],
    "draft": ["outline"], "charts": ["research_b"], "review": ["draft", "charts"],
}
w = waves(deps)
assert w[0] == ["research_a", "research_b", "research_c"], f"Independent tasks share the first wave: {w}"
assert w == [["research_a", "research_b", "research_c"], ["charts", "outline"], ["draft"], ["review"]], f"Got {w}"
try:
    waves({"a": ["b"], "b": ["a"]})
    raised = False
except ValueError:
    raised = True
assert raised, "A cycle can never be scheduled: raise ValueError"
duration = {"research_a": 3, "research_b": 5, "research_c": 2, "outline": 1, "draft": 4, "charts": 2, "review": 1}
assert critical_path(deps, duration) == 11, "The longest chain is research_b → outline → draft → review: 5 + 1 + 4 + 1"
assert critical_path({"x": []}, {"x": 7}) == 7
--- hint
For the waves, repeatedly collect every remaining task whose dependencies are all done; if none are ready but tasks remain, there's a cycle. For the critical path, process tasks wave by wave and set each task's finish time to its duration plus the latest finish among its dependencies.
:::

:::quiz
Q: When does plan-then-execute work better than deciding one step at a time?
+ When the task is predictable and you want the plan reviewed before anything runs
- When the environment changes constantly
- When there are no tools
- Never: interleaved reasoning is always better
E: Up-front plans are reviewable and cheap to execute, but brittle when surprises happen; replanning fixes that.

Q: Three research tasks take 3, 5 and 2 minutes and can run in parallel; a summary step taking 1 minute needs all three. How many minutes does the whole job take with enough workers?
= 6
E: The critical path is the slowest research task (5) plus the summary (1).

Q: Which task is the best fit for an orchestrator with parallel worker agents?
+ Surveying a broad topic where several independent directions can be explored separately
- Editing one tightly coupled function in a codebase
- Answering a simple factual question
- Filling in a short form
E: Parallel workers shine when sub-tasks are independent and each needs a lot of reading.

Q: What's the most reliable way for an agent to check its own work on a coding task?
+ Run the tests and other real checks
- Ask itself whether the code looks right
- Generate the code twice and compare
- Lower the temperature
E: External signals beat self-assessment whenever they're available.
:::
