---
id: landmarks
title: Landmark Papers & Ideas
description: The milestones that shaped modern AI, and what each one showed.
icon: Library
---

Q: The perceptron (Rosenblatt, late 1950s)
A: An early trainable linear classifier inspired by neurons. Its inability to learn XOR in a single layer contributed to the first "AI winter".

Q: Backpropagation popularised (Rumelhart, Hinton and Williams, 1986)
A: Showed that multi-layer networks trained by propagating error gradients backwards learn useful internal representations.

Q: LSTM (Hochreiter and Schmidhuber, 1997)
A: Gated recurrent cells that preserve information over long sequences, overcoming plain RNNs' vanishing gradients.

Q: LeNet (LeCun et al., 1998)
A: Convolutional networks trained with backpropagation read handwritten digits and cheques: the template for modern CNNs.

Q: AlexNet (Krizhevsky, Sutskever and Hinton, 2012)
A: A deep CNN trained on GPUs won the ImageNet challenge by a huge margin (about 15% top-5 error versus 26%), launching the deep learning boom.

Q: word2vec (Mikolov et al., 2013)
A: Learned word embeddings from context prediction at scale, with vector arithmetic capturing analogies.

Q: 2014: GANs, Adam and neural attention
A: Goodfellow et al. introduced GANs; Kingma and Ba introduced Adam; Bahdanau et al. added attention to sequence-to-sequence translation.

Q: ResNet (He et al., 2015)
A: Residual connections made networks with over 100 layers trainable and won ImageNet 2015.

Q: AlphaGo (2016)
A: Deep networks plus Monte Carlo tree search and reinforcement learning defeated Lee Sedol, a world-class Go professional.

Q: "Attention Is All You Need" (Vaswani et al., 2017)
A: The transformer: self-attention without recurrence, parallel across the sequence. The basis of nearly every modern language model.

Q: BERT and GPT (2018)
A: Pretraining transformers on unlabelled text, then fine-tuning: BERT with bidirectional masked-language modelling, GPT with next-token prediction.

Q: GPT-3 and scaling laws (2020)
A: A 175B-parameter model showed strong few-shot, in-context learning; Kaplan et al. showed loss falls as a smooth power law in size, data and compute.

Q: DDPM (Ho et al., 2020)
A: Denoising diffusion probabilistic models made diffusion competitive for image generation with a simple noise-prediction loss.

Q: AlphaFold 2 (2020 to 2021)
A: Predicted protein structures with accuracy approaching experimental methods, a landmark for AI in science.

Q: Chinchilla, InstructGPT and ChatGPT (2022)
A: Chinchilla revised compute-optimal scaling (about 20 tokens per parameter); InstructGPT showed RLHF's power; ChatGPT brought instruction-following assistants to the public.

Q: DPO (Rafailov et al., 2023)
A: Preference optimisation without a reward model or RL loop, derived from the KL-regularised RLHF objective.

Q: Reasoning models (2024 to 2025)
A: Models trained with reinforcement learning on verifiable rewards to think at length before answering (OpenAI's o1, DeepSeek-R1), making test-time compute a new scaling axis.
