# Direct Preference Optimisation, replicated

**A small-scale replication of Rafailov and others (2023), "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", and of the weakness Azar and others (2024) found in it.** In a toy language model with 16 prompts and 8 possible responses to each, DPO trained on comparisons gave the same policy as a Bradley–Terry reward model followed by reinforcement learning, to within rounding error. More comparisons brought it closer to the best possible trade-off between reward and drift: its shortfall fell from {{metric:results/verdict.json:shortfall_smallest:3}} with {{metric:results/verdict.json:smallest_n}} comparisons to {{metric:results/verdict.json:shortfall_largest:3}} with {{metric:results/verdict.json:largest_n}}. But when the labellers never made mistakes, raising β {{metric:results/verdict.json:beta_range:0}}-fold left DPO with {{percent:results/verdict.json:dpo_kept:0}} of its drift from the reference model, while IPO kept {{percent:results/verdict.json:ipo_kept:1}}.

## The claims

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![Reward against KL for the best possible policies and for DPO at three data sizes, and KL against β for DPO and IPO on labels that are never wrong](results/dpo.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`dpo/world.py`](dpo/world.py) | The toy language model: 16 prompts with 8 responses each, a reference policy, a hidden reward and simulated labellers |
| [`dpo/policy.py`](dpo/policy.py) | The KL-regularised objective, its exact solution, and policy gradient |
| [`dpo/preferences.py`](dpo/preferences.py) | Tallying comparisons, the Bradley–Terry loss and the reward model |
| [`dpo/dpo.py`](dpo/dpo.py) | The DPO and IPO losses, and training a policy with each |
| [`experiment.py`](experiment.py) | RLHF against DPO at three data sizes and seven values of β, then labels that are never wrong |
| [`analyse.py`](analyse.py) | Each claim as a check that could fail, and the report |
| [`tests/`](tests) | Unit tests for every module, including finite-difference gradient checks |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python analyse.py    # about fifteen seconds
```

## References

- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D. and Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. *Advances in Neural Information Processing Systems*.
- Azar, M. G. and others (2024). A general theoretical paradigm to understand learning from human preferences. *International Conference on Artificial Intelligence and Statistics*.
- Christiano, P. F., Leike, J., Brown, T. B., Martic, M., Legg, S. and Amodei, D. (2017). Deep reinforcement learning from human preferences. *Advances in Neural Information Processing Systems*.
- Ouyang, L. and others (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*.
- Bradley, R. A. and Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
