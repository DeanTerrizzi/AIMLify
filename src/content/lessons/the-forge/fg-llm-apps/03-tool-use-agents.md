---
id: tool-use-agents
title: Tool Use and Agents
summary: Letting models call functions, the agent loop, when a simple workflow beats an agent, and the guardrails that keep autonomous systems safe and affordable.
minutes: 24
xp: 100
tags: agents, tool use, function calling, ai engineering
---

A language model on its own can only produce text. Give it **tools** (search, a calculator, a database query, a code runner, your company's APIs) and it can look things up and take actions. Put tool use in a loop and you have an **agent**: a model that plans, acts, observes the results and decides what to do next.

## Tool calling

You describe each tool with a name, a description and a **JSON schema** for its arguments. When the model decides a tool would help, instead of a final answer it returns a structured request:

```json
{"tool": "get_order_status", "args": {"order_id": "A-1042"}}
```

**Your code** runs the tool, and you send the result back to the model as a new message. The model never executes anything itself. That boundary is where you enforce permissions, validation and logging. (Many providers also offer built-in tools, such as web search, which run on the provider's servers instead.)

Good tool design matters as much as good prompts: clear names, precise descriptions, small focused tools, informative error messages the model can act on, and outputs that are concise (every token of tool output costs money and context).

## The agent loop

```text
messages = [system prompt, user request]
repeat up to N times:
    reply = model(messages, tools)
    if reply is a final answer: return it
    result = run_tool(reply.tool, reply.args)      # validate first!
    messages += [reply, tool result]
give up gracefully: "I couldn't complete this"
```

This simple loop (often called ReAct, for reasoning plus acting) underlies coding agents, research assistants and customer-service bots. Add a **step limit** and a **budget**, because a confused model can loop forever.

## Workflows before agents

Agents are flexible but harder to test, slower and more expensive. Many problems are better solved by a **workflow**: a fixed sequence of LLM calls and code that you design. Anthropic's guide *Building effective agents* (2024) gave the common patterns their names:

- **Chaining**: extract → classify → draft → check.
- **Routing**: classify the request, then send it to a specialised prompt.
- **Parallelisation**: run independent sub-tasks at once and merge the results.
- **Evaluator–optimiser**: generate, critique against criteria, revise.

Reach for an open-ended agent when the steps genuinely can't be predicted in advance, and when the task's value justifies the cost and risk.

## Guardrails

- **Least privilege**: give each tool the narrowest permissions that work, and keep tools read-only where you can.
- **Human in the loop** for irreversible or costly actions: sending emails, payments, deleting data.
- **Validate arguments** before running a tool, as you would any user input.
- **Treat tool outputs as untrusted.** A web page or email returned by a tool can carry prompt-injection instructions.
- **Log everything**: every step, tool call and result, so you can debug and audit.
- **Evaluate end to end**: task success rate on realistic scenarios, plus cost, latency and the number of steps.

:::callout interview Interview insight
For "design an agent that handles customer refunds", interviewers want boundaries: which actions are automatic and which need approval, what the tools are and what they're allowed to do, how you'd stop prompt injection from an email, how you'd evaluate it before launch, and what happens when the agent is unsure.
:::

:::exercise
id: agent-loop
title: An agent loop with a scripted model
--- prompt
Write `run_agent(model, tools, question, max_steps=5)`. `model(messages)` returns either `{"answer": text}` or `{"tool": name, "args": dict}`. Start with `messages = [{"role": "user", "content": question}]`. On each step call the model and append its reply as `{"role": "assistant", "content": reply}`. If it's an answer, return the answer text. If it's a tool call, run `tools[name](**args)` and append `{"role": "tool", "content": result}`; for an unknown tool, append `{"role": "tool", "content": "error: unknown tool <name>"}` instead of crashing. If `max_steps` model calls pass without an answer, return `"gave up"`.
--- starter
def run_agent(model, tools, question, max_steps=5):
    return model([{"role": "user", "content": question}]).get("answer", "gave up")
--- solution
def run_agent(model, tools, question, max_steps=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        if "answer" in reply:
            return reply["answer"]
        name = reply.get("tool")
        if name in tools:
            result = tools[name](**reply.get("args", {}))
        else:
            result = f"error: unknown tool {name}"
        messages.append({"role": "tool", "content": result})
    return "gave up"
--- tests
def scripted(replies):
    log = []
    def model(messages):
        log.append([m["role"] for m in messages])
        return replies[len(log) - 1]
    return model, log
tools = {"add": lambda a, b: a + b, "lookup": lambda key: {"capital_fr": "Paris"}[key]}
model, log = scripted([{"tool": "add", "args": {"a": 2, "b": 3}}, {"answer": "5"}])
assert run_agent(model, tools, "2 + 3?") == "5", "Run the tool, then return the final answer"
assert log[1] == ["user", "assistant", "tool"], "The tool result must be appended before the next model call"
model, log = scripted([{"tool": "search", "args": {}}, {"tool": "lookup", "args": {"key": "capital_fr"}}, {"answer": "Paris"}])
assert run_agent(model, tools, "Capital of France?") == "Paris", "Recover from an unknown tool and keep going"
model, log = scripted([{"tool": "add", "args": {"a": 1, "b": 1}}] * 10)
assert run_agent(model, tools, "loop forever", max_steps=3) == "gave up", "Stop after max_steps model calls"
assert len(log) == 3, "The model should be called exactly max_steps times"
--- hint
Loop `max_steps` times: call the model, append its reply, return if it has an `"answer"`, otherwise run the tool (or record an error for an unknown one) and append the result.
:::

:::quiz
Q: A model "calls" a tool that you defined. Who actually runs it?
+ Your own application code
- The language model itself, while it writes
- The API provider, automatically
E: The model only emits a structured request; your code decides whether and how to run it.

Q: A support task always goes: classify the request, look up the account, draft a reply. What's usually the better design?
+ A fixed workflow of steps you control
- A fully autonomous agent
- A single prompt with all tools enabled
E: When the steps are predictable, a workflow is cheaper, faster and easier to test.

Q: Which guardrails belong in an agent that can send emails on a user's behalf? (Select all that apply.)
+ Human approval before sending
+ A step limit and budget for the loop
+ Treating content returned by tools as untrusted
- Giving the agent full access to every system "just in case"
E: Least privilege limits the damage of any mistake or injected instruction.

Q: Why does every agent loop need a maximum number of steps?
+ A confused model can loop without end
- APIs reject long conversations, and return an error that the agent can't read
- Tools can only be called once
E: Bounded loops fail gracefully instead of running up costs.
:::
