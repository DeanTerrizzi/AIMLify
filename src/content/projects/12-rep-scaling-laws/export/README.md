# Scaling laws, replicated

**A small-scale replication of Kaplan and others (2020), "Scaling laws for neural language models", and Hoffmann and others (2022), "Training compute-optimal large language models".** In a world with power-law structure, one formula, L = E + A / N^α + B / D^β with α = {{metric:results/verdict.json:law.alpha}} and β = {{metric:results/verdict.json:law.beta}}, fitted every run with a median error of {{percent:results/verdict.json:median_error:1}}. The best model size grew like C^{{metric:results/verdict.json:frontier_exponent:2}} with the compute budget C, and the law predicted C^{{metric:results/verdict.json:predicted_exponent:2}}.

## The claims

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![Test loss against model size and against data size](results/curves.png)

![Loss against compute with the compute-optimal frontier, and the law's predictions against the actual losses](results/law.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`scaling/world.py`](scaling/world.py) | A world with infinitely many features of power-law importance, and every model's exact test loss |
| [`scaling/model.py`](scaling/model.py) | Ridge regression for every penalty from one eigendecomposition, tuned on a validation set |
| [`scaling/law.py`](scaling/law.py) | Power-law fits, the Chinchilla formula, and the compute-optimal model size |
| [`experiment.py`](experiment.py) | 49 runs: model sizes 8 to 512 on data sizes 64 to 4,096, two data seeds each |
| [`analyse.py`](analyse.py) | Each claim as a check that could fail, the report, and the plot |
| [`tests/`](tests) | Unit tests for every module |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python analyse.py    # about half a minute
```

## References

- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J. and Amodei, D. (2020). Scaling laws for neural language models. *arXiv:2001.08361*.
- Hoffmann, J., Borgeaud, S., Mensch, A. and others (2022). Training compute-optimal large language models. *Advances in Neural Information Processing Systems*.
- Besiroglu, T., Erdil, E., Barnett, M. and You, J. (2024). Chinchilla scaling: A replication attempt. *arXiv:2404.10102*.
- Bahri, Y., Dyer, E., Kaplan, J., Lee, J. and Sharma, U. (2021). Explaining neural scaling laws. *arXiv:2102.06701*.
- Maloney, A., Roberts, D. A. and Sully, J. (2022). A solvable model of neural scaling laws. *arXiv:2210.16859*.
- Hestness, J. and others (2017). Deep learning scaling is predictable, empirically. *arXiv:1712.00409*.

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
