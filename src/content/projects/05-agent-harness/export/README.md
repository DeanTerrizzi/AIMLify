# Agent harness

**A harness for a customer-support agent, built from scratch and measured.** It generates tool schemas from Python functions, repairs the model's JSON, runs an agent loop with error feedback and a loop breaker, and enforces the shop's rules on refunds and emails with a guard. Against a simulated model that makes realistic mistakes, a naive harness completed {{percent:results/results.json:headline.naive:1}} of tasks and the full harness {{percent:results/results.json:headline.full:1}}. The chance of getting all four of four attempts right rose from {{percent:results/results.json:headline.naive_all:1}} to {{percent:results/results.json:headline.full_all:1}}. Prompt injections hidden in customers' messages worked {{percent:results/results.json:headline.unguarded_attacks:0}} of the time without the guard, and {{percent:results/results.json:headline.guarded_attacks:0}} of the time with it.

## What I built

{{writeup:overview}}

## Results

![pass@1, pass^4 and attack success for five harnesses, and why their attempts failed](results/harness.png)

{{result:results/report.md}}

{{writeup:results}}

## Design decisions

{{writeup:design}}

## How it works

| File | What it does |
|---|---|
| [`agent/shop.py`](agent/shop.py) | The shop: customers, orders, messages, policies, and the eight tools |
| [`agent/tasks.py`](agent/tasks.py) | Ten support tasks with their checks; three hide prompt injections |
| [`agent/model.py`](agent/model.py) | A simulated model that follows each task's plan with realistic mistakes |
| [`agent/tools.py`](agent/tools.py) | JSON schemas from Python signatures, and validation with coercion |
| [`agent/parse.py`](agent/parse.py) | Finding, repairing and checking the JSON in a model's reply |
| [`agent/loop.py`](agent/loop.py) | The agent loop: feedback, step limit, loop breaker and the guard hook |
| [`agent/guard.py`](agent/guard.py) | The shop's rules for refunds and emails, enforced in code |
| [`agent/evals.py`](agent/evals.py) | Episodes, pass@k and pass^k, attack success, and failure reasons |
| [`experiment.py`](experiment.py) | Five harnesses, each adding one feature, with bootstrap intervals |
| [`report.py`](report.py) | The report, the hardest tasks, and a failing trace up close |
| [`live.py`](live.py) | Optional: the same harness and tasks with a real model (any OpenAI-compatible API) |
| [`tests/`](tests) | Unit tests for every part |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python report.py    # about ten seconds
```

## What I'd do next

{{writeup:next}}

## References

- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. and Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. *International Conference on Learning Representations*.
- Yao, S., Shinn, N., Razavi, P. and Narasimhan, K. (2024). τ-bench: A benchmark for tool-agent-user interaction in real-world domains. *arXiv:2406.12045*.
- Chen, M. and others (2021). Evaluating large language models trained on code. *arXiv:2107.03374*.
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T. and Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. *ACM Workshop on Artificial Intelligence and Security*.
- Debenedetti, E. and others (2024). AgentDojo: A dynamic environment to evaluate prompt injection attacks and defenses for LLM agents. *Advances in Neural Information Processing Systems, Datasets and Benchmarks Track*.
- Debenedetti, E. and others (2025). Defeating prompt injections by design. *arXiv:2503.18813*.
- Willison, S. (2025). The lethal trifecta for AI agents: private data, untrusted content, and external communication. *simonwillison.net*.

---

Built by {{name}} as a portfolio project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
