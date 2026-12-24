---
id: agent-loop
title: Inside the Agent Loop
summary: Make the basic agent loop robust. Observations, actions and stop conditions; budgets; detecting when an agent is stuck; turning tool errors into feedback; and why reliability compounds badly over many steps.
minutes: 22
xp: 85
tags: agents, agent loop, reliability, tool use
added: 0.5.0
---

You've met the basic agent loop: call the model, run the tool it asks for, append the result, repeat until it answers. That loop fits in ten lines. Making it **reliable** is most of the work of building agents, and that's what this lesson is about.

## The loop as a policy

It helps to see an agent the way reinforcement learning does. At each step the agent receives an **observation** (the conversation so far, tool results, the state of its environment) and chooses an **action**: call a tool, ask the user, or finish. The language model is the *policy* that maps observations to actions. Everything else (the tools, the environment, the loop and its rules) is the **harness** you build around it. A good harness can make a mediocre model useful, and a bad one can make a great model useless.

## Why reliability compounds

If each step succeeds with probability $p$, and a task needs $n$ steps that must all succeed, the task succeeds with probability roughly $p^n$. At 95% per step:

| Steps | Task success |
|---|---|
| 5 | 77% |
| 10 | 60% |
| 20 | 36% |

So a long-horizon agent needs either very reliable steps or the ability to **notice and recover from failures**, which is what the rest of this lesson is about.

## Stop conditions

Every loop needs several ways to end:

- **A final answer** or a "done" action.
- **A step limit**, so a confused model can't loop forever.
- **A budget** in tokens, money or wall-clock time. Long contexts get more expensive with every step, because each call re-reads the whole history.
- **Stuck detection**: the same tool called with the same arguments several times in a row means the agent isn't making progress. Either nudge it ("you've already tried that; try something different") or stop.
- **Escalation**: hand over to a human, with a summary of what was tried, when the agent is unsure or the action is risky.

Stopping isn't failure. "I couldn't complete this; here's what I found" is far better than a confident wrong answer or a runaway bill.

## Errors are observations

Tools fail: timeouts, rate limits, invalid arguments, missing records. A fragile harness crashes. A robust one **turns errors into observations** the model can act on:

- **Return the error message to the model**, written to help it fix the call: "order_id must look like A-1234; got '1234'" beats "400 Bad Request".
- **Retry transient failures in the harness** (timeouts, rate limits) with exponential backoff, without bothering the model.
- **Validate arguments before calling the tool**, and send validation errors back the same way.
- **Cap repeated failures**: after a few consecutive errors, stop and escalate.

## Keeping humans informed

Long-running agents should **stream progress** (which step they're on, what they found), accept **interruptions** and new instructions mid-task, and **ask clarifying questions** when the request is ambiguous rather than guessing. Logging every observation and action, a *trajectory*, makes failures debuggable and gives you data for evaluation.

:::widget agent-loop
:::

:::exercise
id: agents-robust-loop
title: A robust agent loop
--- prompt
Write `run_agent(model, tools, task, max_steps=10, budget=1.0)`, returning a dict `{"status": ..., "answer": ..., "steps": ...}`.

`model(messages)` returns either `{"answer": text, "cost": c}` or `{"tool": name, "args": dict, "cost": c}`. Start with `messages = [{"role": "user", "content": task}]`, then on each step:

1. Call the model, add its `cost` to the running total and append `{"role": "assistant", "content": reply}`. If the total now exceeds `budget`, stop with status `"over budget"`.
2. If the reply is an answer, stop with status `"answered"` and that answer.
3. If the same tool has now been called with the same arguments **three times in a row**, stop with status `"stuck"`.
4. Otherwise run the tool. If it raises an exception, append `{"role": "tool", "content": "error: <message>"}` and carry on; if it succeeds, append its result the same way (without the `error:` prefix).

If `max_steps` model calls pass without stopping, return status `"gave up"`. `"steps"` is the number of model calls made, and `"answer"` is `None` unless the status is `"answered"`.
--- starter
def run_agent(model, tools, task, max_steps=10, budget=1.0):
    messages = [{"role": "user", "content": task}]
    for step in range(max_steps):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        if "answer" in reply:
            return {"status": "answered", "answer": reply["answer"], "steps": step + 1}
        result = tools[reply["tool"]](**reply["args"])
        messages.append({"role": "tool", "content": result})
    return {"status": "gave up", "answer": None, "steps": max_steps}
--- solution
def run_agent(model, tools, task, max_steps=10, budget=1.0):
    messages = [{"role": "user", "content": task}]
    spent = 0.0
    last_call, repeats = None, 0
    for step in range(1, max_steps + 1):
        reply = model(messages)
        spent += reply.get("cost", 0.0)
        messages.append({"role": "assistant", "content": reply})
        if spent > budget:
            return {"status": "over budget", "answer": None, "steps": step}
        if "answer" in reply:
            return {"status": "answered", "answer": reply["answer"], "steps": step}
        call = (reply["tool"], tuple(sorted(reply.get("args", {}).items())))
        repeats = repeats + 1 if call == last_call else 1
        last_call = call
        if repeats >= 3:
            return {"status": "stuck", "answer": None, "steps": step}
        try:
            result = tools[reply["tool"]](**reply.get("args", {}))
        except Exception as e:
            result = f"error: {e}"
        messages.append({"role": "tool", "content": result})
    return {"status": "gave up", "answer": None, "steps": max_steps}
--- tests
def scripted(replies):
    seen = []
    def model(messages):
        seen.append(messages[-1])
        return replies[min(len(seen) - 1, len(replies) - 1)]
    return model, seen
def flaky():
    raise TimeoutError("weather service timed out")
tools = {"weather": flaky, "add": lambda a, b: a + b}
model, seen = scripted([{"tool": "weather", "args": {}, "cost": 0.1}, {"answer": "Try again later", "cost": 0.1}])
out = run_agent(model, tools, "Weather?")
assert out["status"] == "answered", f"A failing tool shouldn't crash the loop: got {out}"
assert seen[1]["content"].startswith("error:") and "timed out" in seen[1]["content"], "Send the error message back to the model as a tool result"
model, _ = scripted([{"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.01}])
out = run_agent(model, tools, "loop")
assert out == {"status": "stuck", "answer": None, "steps": 3}, f"Three identical calls in a row means stuck, got {out}"
model, _ = scripted([{"tool": "add", "args": {"a": 1, "b": i}, "cost": 0.3} for i in range(10)])
out = run_agent(model, tools, "expensive")
assert out == {"status": "over budget", "answer": None, "steps": 4}, f"Stop as soon as spending exceeds the budget, got {out}"
model, _ = scripted([{"tool": "add", "args": {"a": i, "b": 0}, "cost": 0.01} for i in range(20)])
assert run_agent(model, tools, "long", max_steps=5) == {"status": "gave up", "answer": None, "steps": 5}
model, _ = scripted([{"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.0}, {"tool": "add", "args": {"a": 1, "b": 3}, "cost": 0.0}, {"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.0}, {"answer": "3", "cost": 0.0}])
assert run_agent(model, tools, "varied")["status"] == "answered", "Only identical calls in a row count as stuck"
model, seen = scripted([{"tool": "add", "args": {"a": i, "b": 0}, "cost": 0.0} for i in range(20)])
run_agent(model, tools, "count the calls", max_steps=5)
assert len(seen) == 5, f"max_steps = 5 allows exactly five model calls, got {len(seen)}"
model, _ = scripted([{"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.0}, {"tool": "add", "args": {"b": 2, "a": 1}, "cost": 0.0}, {"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.0}])
assert run_agent(model, tools, "same call")["steps"] == 3, "The order in which the arguments are written doesn't make it a different call"
model, _ = scripted([{"tool": "add", "args": {"a": 1, "b": 2}, "cost": 0.5}, {"answer": "3", "cost": 0.5}])
assert run_agent(model, tools, "exact") == {"status": "answered", "answer": "3", "steps": 2}, "Spending exactly the budget doesn't exceed it"
--- hint
Track `spent`, the previous call as a hashable `(tool, tuple(sorted(args.items())))`, and a count of consecutive repeats. Wrap the tool call in `try`/`except Exception as e` and append `f"error: {e}"`.
:::

:::quiz
Q: Each step of an agent succeeds 95% of the time, independently. Roughly what is the chance that a 20-step task succeeds?
= 0.36 ~ 3%
E: 0.95²⁰ ≈ 0.36. Long tasks need very reliable steps, or recovery from failures.

Q: A tool times out because of a brief network problem. Where is the best place to handle it?
+ In the harness: retry with backoff, and only tell the model if the retries fail
- Tell the model immediately and let it decide
- Crash the run so a human notices
- Ignore it and pretend the tool returned nothing
E: Transient failures are the harness's job; don't spend model calls, or confuse the model, on them.

Q: Why does each step of a long agent run cost more than the one before?
+ Each model call re-reads the whole growing history of messages and tool results
- Providers raise prices during long sessions
- Tools charge more as they're used
- The model's weights grow
E: Input tokens accumulate, so long runs need budgets, and trimming or summarising old steps.

Q: An agent calls search("refund policy") for the third time in a row. What should the harness do?
+ Treat it as stuck: nudge it to try something different, or stop and escalate
- Keep going until the step limit
- Cache the search result and continue silently
- Increase the temperature to zero
E: Repeated identical calls mean no progress; detecting them saves budget and surfaces the failure.
:::
