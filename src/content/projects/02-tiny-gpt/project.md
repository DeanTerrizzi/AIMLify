---
id: tiny-gpt
title: Tiny GPT
tagline: Train a GPT language model from scratch, running on the deep-learning library you built, and watch it learn to write like Shakespeare.
icon: ScrollText
gradient: from-violet-500 to-fuchsia-500
hours: 6
roles: researcher, ml-engineer, ai-engineer
requires: minigrad
repo: tiny-gpt
added: 0.2.0
notebook: tiny-gpt-port
notebook_blurb: Load the weights you trained into a PyTorch version of your model, check that both make exactly the same predictions, measure the speed-up, then train a model 50 times bigger on a free GPU.
---
Every large language model, from GPT-2 to today's assistants, is the same few ideas stacked many times: tokens, embeddings, attention, residual blocks and a next-token objective. In this project you build all of them yourself, **on top of the minigrad library from your first project**, and train a small GPT on Shakespeare.

You'll write:

- a character tokenizer, and byte-pair encoding (BPE), the tokenizer family GPT models use;
- token and position embeddings and layer normalisation;
- causal multi-head self-attention, checked against a plain NumPy implementation and tested so the future can't leak into the past;
- the transformer: pre-norm residual blocks, an MLP and a language-model head;
- text generation with temperature and top-k sampling;
- a training run with warm-up, cosine decay and gradient clipping that takes your model from random noise to something that looks like a play.

**Why it impresses.** "I built a deep-learning library and trained a GPT on it" is a strong line on a CV. It shows you understand the whole stack, from the chain rule up to sampling, not just how to call `model.generate()`. Attention, causal masking, the $\sqrt{d}$ scaling, warm-up and BPE are all standard interview topics, and now you'll have implemented each one.

There's an optional extra at the end: a Colab notebook that helps you port your model to real PyTorch and train a bigger version on a free GPU.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what is this model, what does it run on (your own library!), and what did it learn to do?
:::

:::writeup
id: design
title: How it works
words: 80
--- prompt
Walk a reader through one forward pass, from characters to the next-character prediction. Then explain **one design decision** you can now defend: the causal mask, dividing by $\sqrt{d}$, pre-norm residual blocks, warm-up, or why BPE beats characters for real models.
:::

:::writeup
id: results
title: Results
words: 30
--- prompt
How far did the validation loss fall, and in how long? Quote a line or two from `results/samples.txt`. What does the model get right (names, line breaks, rhythm), and what still gives it away?
:::

:::writeup
id: next
title: What I'd do next
words: 25
--- prompt
What would make it better? For example: BPE tokens instead of characters, more layers, a longer context, dropout, training longer on a GPU with the PyTorch port, or a bigger dataset.
:::
