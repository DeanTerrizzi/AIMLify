# Winning lottery tickets, replicated

**A small-scale replication of Frankle and Carbin (2019), "The lottery ticket hypothesis: finding sparse, trainable neural networks".** Pruned to {{percent:results/verdict.json:sparsest:1}} of its weights and rewound to its original starting values, a 64-300-100-10 network still scored {{percent:results/verdict.json:sparsest_ticket_acc:1}} on held-out digits, against {{percent:results/verdict.json:dense_acc:1}} for the full network. The same structure from a new random start scored {{percent:results/verdict.json:sparsest_reinit_acc:1}}.

## The claim

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![Test accuracy and training speed against the fraction of weights remaining](results/lottery.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`ticket/data.py`](ticket/data.py) | scikit-learn's 8 × 8 digits, split into 600 training, 300 validation and 897 test images |
| [`ticket/mlp.py`](ticket/mlp.py) | A 64-300-100-10 ReLU network with backpropagation |
| [`ticket/prune.py`](ticket/prune.py) | Layer-by-layer magnitude pruning with masks |
| [`ticket/train.py`](ticket/train.py) | Training that keeps pruned weights at zero, early-stopping bookkeeping, and rewinding |
| [`experiment.py`](experiment.py) | Seven rounds of iterative pruning, each with a one-shot control and a new-random-start control |
| [`analyse.py`](analyse.py) | Each claim as a check that could fail, and the report |
| [`tests/`](tests) | Unit tests for every module |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python analyse.py    # about half a minute
```

## References

- Frankle, J. and Carbin, M. (2019). The lottery ticket hypothesis: Finding sparse, trainable neural networks. *International Conference on Learning Representations*.
- Han, S., Pool, J., Tran, J. and Dally, W. J. (2015). Learning both weights and connections for efficient neural networks. *Advances in Neural Information Processing Systems*.
- Liu, Z., Sun, M., Zhou, T., Huang, G. and Darrell, T. (2019). Rethinking the value of network pruning. *International Conference on Learning Representations*.
- Zhou, H., Lan, J., Liu, R. and Yosinski, J. (2019). Deconstructing lottery tickets: Zeros, signs, and the supermask. *Advances in Neural Information Processing Systems*.
- Frankle, J., Dziugaite, G. K., Roy, D. M. and Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. *International Conference on Machine Learning*.

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
