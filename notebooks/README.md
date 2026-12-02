# AIMLify notebooks

The AIMLify app runs Python in your browser, where PyTorch isn't available. These notebooks fill that gap: they run real PyTorch on a free GPU in Google Colab. Open one, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

| Notebook | What you'll do | Linked from |
|---|---|---|
| [PyTorch Basics](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/pytorch-basics.ipynb) | Tensors, autograd, `nn.Module`, a complete training loop on handwritten digits, CPU versus GPU timing | The Forge › Real PyTorch |
| [Tiny GPT](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/tiny-gpt.ipynb) | Build a decoder-only transformer from its parts and train it to write Shakespeare-like text | Latent Space › The Transformer, Block by Block |
| [GPU Speed](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/gpu-speed.ipynb) | Measure matmul throughput, memory bandwidth, the roofline, mixed precision and batching on a real GPU | The Forge › GPU Fundamentals |
| [Port Your Tiny GPT to PyTorch](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/tiny-gpt-port.ipynb) | Load the weights from your Tiny GPT project into a PyTorch port, check both give the same predictions, measure the speed-up, then train a model 50 times bigger | Projects › Tiny GPT |
| [Ask the Docs, with a Language Model](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/ask-the-docs-llm.ipynb) | Put a free open-source chat model behind your Ask the Docs retriever and evaluate its answers: citations, refusals and support | Projects › Ask the Docs |

The two project notebooks work best with your exported project repo: push it to GitHub (public), then paste its address into `MY_REPO` at the top. Without one, they fall back to fresh weights or a stand-in retriever.

## Testing

CI runs every notebook end to end on a CPU in quick mode (small models, no downloads; the Ask the Docs notebook uses a stand-in for the language model):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn matplotlib
AIML_QUICK=1 python scripts/run-notebooks.py notebooks/*.ipynb
```

The CI job for projects also runs the two project notebooks against the repos exported from the reference solutions, by setting `AIML_TINY_GPT_DIR` and `AIML_ASK_DOCS_DIR`.

Keep notebooks free of saved outputs, and make sure any new notebook respects `AIML_QUICK` so CI stays fast.
