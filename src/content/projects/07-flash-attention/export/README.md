# FlashAttention from scratch

**FlashAttention's forward and backward passes, written from scratch, with every element of memory traffic counted.** Both agree with standard attention and its gradients to {{metric:results/results.json:headline.digits}} decimal places. At {{metric:results/results.json:headline.longest}} tokens, the forward pass moved {{percent:results/results.json:headline.saving:0}} less data between GPU memory and the chip than unfused attention, exactly as my traffic model predicted. It also never stores the {{metric:results/results.json:headline.kept_standard}} probabilities per head that a standard backward pass keeps at {{metric:results/results.json:headline.kept_length}} tokens ({{metric:results/results.json:headline.kept_gib:0}} GiB in fp16). Its traffic still grows with the square of the length (a slope of {{metric:results/results.json:headline.length_slope:2}} on a log-log plot), so the gain comes from moving less at every step, not from a better complexity. A roofline model predicts forward-pass speed-ups at 4,096 tokens of {{metric:results/results.json:headline.t4:1}}× on a T4, {{metric:results/results.json:headline.a100:1}}× on an A100 and {{metric:results/results.json:headline.h100:1}}× on an H100. When generating text for one long conversation, splitting the cache into {{metric:results/results.json:headline.decode_chunks}} chunks is predicted to make attention {{metric:results/results.json:headline.decode_speedup:1}}× faster on an A100, but only {{metric:results/results.json:headline.t4_decode_speedup:2}}× faster on a T4.

## What I built

{{writeup:overview}}

## Results

![Memory traffic against sequence length and on-chip memory, and predicted decoding speed-ups](results/flash.png)

{{result:results/report.md}}

{{writeup:results}}

## Design decisions

{{writeup:design}}

## How it works

| File | What it does |
|---|---|
| [`flash/memory.py`](flash/memory.py) | A toy GPU memory: tensors in HBM, tiles on chip, and a count of every element moved |
| [`flash/standard.py`](flash/standard.py) | Unfused attention: four kernels and six passes over s × s matrices |
| [`flash/reference.py`](flash/reference.py) | Attention and its gradients computed directly: the ground truth |
| [`flash/forward.py`](flash/forward.py) | The forward pass in tiles, with the online softmax and causal skipping |
| [`flash/backward.py`](flash/backward.py) | The backward pass, recomputing the probabilities from the saved log-sum-exp |
| [`flash/iomodel.py`](flash/iomodel.py) | Exact traffic formulas, tile sizes for an on-chip memory, and the roofline |
| [`flash/decode.py`](flash/decode.py) | FlashDecoding: a split KV cache, partial results combined, and a model of the speed-up |
| [`flash/gpus.py`](flash/gpus.py) | Rough specifications of the T4, A100 and H100 |
| [`benchmark.py`](benchmark.py) | The measurements, the check against the model, the predictions, the report and the figure |
| [`tests/`](tests) | Unit tests for every part |

## Run it

```bash
pip install -r requirements.txt
pytest
python benchmark.py    # about five seconds
```

## On a real GPU

The [companion notebook](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/flash-attention-gpu.ipynb) runs attention on a free Colab GPU. It measures the memory and time of standard attention against PyTorch's fused kernel, checks which kernel PyTorch actually picked, and compares this model's predictions with the measurements.

## What I'd do next

{{writeup:next}}

## References

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A. and Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems*.
- Dao, T. (2024). FlashAttention-2: Faster attention with better parallelism and work partitioning. *International Conference on Learning Representations*.
- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P. and Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *Advances in Neural Information Processing Systems*.
- Milakov, M. and Gimelshein, N. (2018). Online normalizer calculation for softmax. *arXiv:1805.02867*.
- Rabe, M. N. and Staats, C. (2021). Self-attention does not need O(n²) memory. *arXiv:2112.05682*.
- Dao, T., Haziza, D., Massa, F. and Sizov, G. (2023). Flash-Decoding for long-context inference. *PyTorch blog*.
- Williams, S., Waterman, A. and Patterson, D. (2009). Roofline: An insightful visual performance model for multicore architectures. *Communications of the ACM*.

---

Built by {{name}} as a portfolio project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
