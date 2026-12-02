# Tiny GPT

**A small GPT language model, trained from scratch on Shakespeare, running on [my own deep-learning library](minigrad/).** No PyTorch: every layer, gradient and optimiser step here is my own code.

{{writeup:overview}}

## What it writes

After {{metric:results/metrics.json:steps}} training steps (validation loss {{metric:results/metrics.json:final_val_loss}} nats per character), prompted with `ROMEO:`:

```text
{{result:results/samples.txt}}
```

## What's inside

| File | What it does |
|---|---|
| [`tinygpt/tokenizer.py`](tinygpt/tokenizer.py) | A character tokenizer, and byte-pair encoding (BPE) as used by GPT models |
| [`tinygpt/layers.py`](tinygpt/layers.py) | Token and position embeddings, layer normalisation |
| [`tinygpt/attention.py`](tinygpt/attention.py) | Causal multi-head self-attention |
| [`tinygpt/model.py`](tinygpt/model.py) | Pre-norm transformer blocks and the GPT itself |
| [`tinygpt/sample.py`](tinygpt/sample.py) | Text generation with temperature and top-k sampling |
| [`train.py`](train.py) | Training: AdamW, linear warm-up with cosine decay, gradient clipping |
| [`minigrad/`](minigrad) | My autograd library (tensors, backpropagation, layers, optimisers), from my previous project |
| [`tests/`](tests) | Tests for every module, including causality checks and a plain NumPy reference for attention |

## How it works

{{writeup:design}}

## Results

| Metric | Value |
|---|---|
| Parameters | {{metric:results/metrics.json:parameters}} |
| Validation loss | {{metric:results/metrics.json:initial_val_loss}} → {{metric:results/metrics.json:final_val_loss}} nats per character |
| Training steps | {{metric:results/metrics.json:steps}} |
| Characters seen | {{metric:results/metrics.json:tokens_seen}} |
| Training time | {{metric:results/metrics.json:seconds}} s |

![Loss curve](results/loss_curve.png)

{{writeup:results}}

## What I'd do next

{{writeup:next}}

## Run it yourself

```bash
pip install -r requirements.txt
pytest            # every test
python train.py   # trains the model and rewrites results/ (a few minutes on a laptop)
```

---

Built by {{name}} as a portfolio project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). The training text is an excerpt of Shakespeare's plays (public domain), from Andrej Karpathy's "tiny Shakespeare" dataset. Released under the MIT License.
