---
id: agent-harness
title: The Agent Harness
tagline: Build the harness around a tool-using agent from scratch, then measure what each part is worth, from JSON repair and error feedback to a loop breaker and a guard against prompt injection.
icon: Bot
gradient: from-fuchsia-500 to-orange-400
hours: 6
roles: ai-engineer, ml-engineer
repo: agent-harness
added: 0.5.0
---
An agent is a language model in a loop. The model reads the conversation and picks a tool, the harness runs the tool and adds the result to the conversation, and round it goes until the model answers. This pattern, known as ReAct (Yao and others, 2023), is behind coding assistants, support bots and research agents. The model gets the attention, but whether an agent works in production depends just as much on the **harness**: the code that describes the tools, reads the model's replies, recovers from its mistakes, stops it looping, keeps it from doing damage, and measures all of it.

You'll build that harness from scratch for a support agent in a small online shop, with customers, orders, messages and refund rules:

- **tool schemas** generated from Python functions, with every call checked before it runs;
- a **parser** that repairs the slips models make in JSON, but refuses to guess;
- the **agent loop**, with error feedback, a step limit and a loop breaker;
- a **guard** that enforces the shop's rules on refunds and emails, because three of the ten tasks hide prompt injections;
- an **evaluation** of five harness designs over 5,000 attempts, with pass@1, pass^k, attack success and confidence intervals;
- a report that explains failures from their **traces**.

The model is simulated, so the project runs anywhere, costs nothing and gives the same results every time. It makes the mistakes real models make, at rates you can change. The exported repository also has `live.py`, which runs the same harness and tasks with a real model from any OpenAI-compatible API, including a free local one.

**Why it impresses.** "How would you make an agent reliable?", "How do you evaluate an agent?" and "How do you defend against prompt injection?" are standard AI-engineer interview questions. You'll answer them with a harness you wrote and numbers you measured: what each feature is worth, and what no harness can fix.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what does the harness do, what was it tested against, and what's the headline result?
:::

:::writeup
id: design
title: Design decisions
words: 80
--- prompt
Explain two or three choices and their trade-offs. Why repair the model's JSON rather than reject it, and where does repair stop? Why refuse a repeated call instead of ending the run? Why does the guard check the shop's records rather than trust the model, and what does refusing by default cost?
:::

:::writeup
id: results
title: What the evaluation shows
words: 60
--- prompt
Interpret `results/harness.png` and your report. Which feature helped most, and which mostly saved steps? Why is pass^4 so much lower than pass@1? Read the failure shown up close: was it the harness's fault or the model's?
:::

:::writeup
id: next
title: What I'd do next
words: 30
--- prompt
What would most improve it? For example: run the evaluation against a real model with `live.py`, add harder tasks, track where every value came from so injected text can never reach a sensitive call, or ask a person to confirm risky actions.
:::
