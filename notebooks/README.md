# AIMLify notebooks

The AIMLify app runs Python in your browser, where PyTorch isn't available. These notebooks fill that gap: they run real PyTorch on a free GPU in Google Colab. Open one, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

| Notebook | What you'll do | Linked from |
|---|---|---|
| [PyTorch Basics](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/pytorch-basics.ipynb) | Tensors, autograd, `nn.Module`, a complete training loop on handwritten digits, CPU versus GPU timing | The Forge › Real PyTorch |
| [Tiny GPT](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/tiny-gpt.ipynb) | Build a decoder-only transformer from its parts and train it to write Shakespeare-like text | Latent Space › The Transformer, Block by Block |
| [GPU Speed](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/gpu-speed.ipynb) | Measure matmul throughput, memory bandwidth, the roofline, mixed precision and batching on a real GPU | The Forge › GPU Fundamentals |

## Testing

CI runs every notebook end to end on a CPU in quick mode (small models, no downloads):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn matplotlib
AIML_QUICK=1 python scripts/run-notebooks.py notebooks/*.ipynb
```

Keep notebooks free of saved outputs, and make sure any new notebook respects `AIML_QUICK` so CI stays fast.
