---
id: brief-history-of-ai
title: A Short History of AI
summary: From the perceptron to reasoning models, the booms, the winters, and the one lesson that keeps repeating.
minutes: 14
xp: 50
tags: history, deep learning, transformers
---

The field is younger than it feels and older than most people think. Knowing its history helps you read papers, spot hype, and understand why today's methods look the way they do.

## The first boom (1950s–1960s)

- **1950.** Alan Turing asks whether machines can think and proposes the imitation game, later called the Turing test.
- **1956.** The Dartmouth workshop gives the field its name, *artificial intelligence*, and wildly optimistic goals.
- **1958.** Frank Rosenblatt's **perceptron** learns to classify simple patterns by adjusting weights after each mistake. It's the ancestor of every neural network.

The perceptron draws a single straight line between classes. In **1969**, Minsky and Papert's book *Perceptrons* showed that a single layer can't even learn XOR. Multilayer networks could, but nobody had a practical way to train them, and funding dried up.

## Winters and expert systems (1970s–1980s)

AI's first **winter** followed. The 1980s revival was built on **expert systems**: hand-written if–then rules from human experts. They worked in narrow domains but were brittle and expensive to maintain, and a second winter followed late in the decade.

Meanwhile, in **1986** Rumelhart, Hinton and Williams popularised **backpropagation**: using the chain rule to compute how every weight in a multilayer network affects the error. That solved the training problem Minsky and Papert had pointed to, but computers were too slow and datasets too small for it to shine yet.

## Statistical learning (1990s–2000s)

Machine learning turned to statistics. **Support vector machines** (1995), **random forests** (2001) and **boosting** gave strong, well-understood results with modest data. Neural networks didn't vanish: Yann LeCun's convolutional networks read cheques for banks, and the **LSTM** (1997) learned from sequences. In **1997** IBM's Deep Blue beat the world chess champion, using search, not learning.

## The deep-learning revolution (2012–2017)

Three things arrived together: big labelled datasets (**ImageNet**, 2009), fast parallel hardware (**GPUs**), and better training tricks. In **2012**, a deep convolutional network called **AlexNet** won the ImageNet competition with a top-5 error of 15.3%, against 26.2% for the next entry. Within a few years deep learning dominated vision, speech and translation.

- **2013.** word2vec turns words into vectors whose geometry captures meaning.
- **2014.** Generative adversarial networks learn to generate new images; the Adam optimiser is published.
- **2015.** Residual networks train more than 100 layers deep.
- **2016.** AlphaGo beats Lee Sedol at Go, a game long thought decades away.
- **2017.** *Attention Is All You Need* introduces the **transformer**, which drops recurrence and relies entirely on attention. It parallelises well on GPUs, and it would come to run nearly everything.

## Scale (2018–2022)

- **2018–2020.** BERT and the GPT series show that a transformer pretrained on huge amounts of text can be adapted to almost any language task. GPT-3 (2020) has 175 billion parameters and can learn tasks from examples in the prompt.
- **2020.** Scaling-law papers show that loss falls predictably as you grow models, data and compute together. **Chinchilla** (2022) refines the recipe: train on many more tokens per parameter.
- **2020–2022.** Diffusion models make image generation practical.
- **2022.** Instruction tuning and **reinforcement learning from human feedback (RLHF)** turn raw language models into helpful assistants. ChatGPT reaches a hundred million users in about two months.

## Assistants, reasoning and agents (2023 onward)

Models became multimodal (text, images, audio), open-weight models narrowed the gap with closed ones, and **reasoning models** (OpenAI's o1 in 2024, then DeepSeek-R1 in early 2025) learned through reinforcement learning to think step by step before answering. Tool use and **agents**, models that plan, call APIs and write and run code, became everyday products. Each step created new engineering problems: evaluation, reliability, cost, safety. Those problems are exactly the jobs this app prepares you for.

:::callout history The bitter lesson
In a 2019 essay, Richard Sutton observed that, over 70 years, general methods that scale with computation (search and learning) have beaten methods built on human knowledge, again and again. Researchers kept hand-crafting clever features; then more data and compute swept them away. Whether this keeps holding is debated, but it's the best single summary of the field's history.
:::

## What to take from this

1. **Ideas often wait for hardware and data.** Backprop is from the 1980s; it took GPUs and ImageNet to make it change the world.
2. **Hype cycles are real.** Two winters followed overpromising. Be precise about what models can and can't do.
3. **Engineering became the bottleneck.** Today's frontier depends as much on data pipelines, distributed training and evaluation as on new maths. That's good news if you're an engineer.

:::quiz
Q: What limitation of the single-layer perceptron did Minsky and Papert highlight in 1969?
- It could not be trained with gradient descent
+ It cannot learn functions that aren't linearly separable, such as XOR
- It needed too much memory
- It only worked on images
E: A single perceptron draws one straight boundary, and XOR's classes can't be split by one line.

Q: Which three ingredients came together to start the deep-learning revolution around 2012? (Select all that apply.)
+ Large labelled datasets like ImageNet
+ Fast parallel hardware (GPUs)
+ Better training techniques
- The invention of the transformer
E: The transformer arrived in 2017, five years after AlexNet.

Q: What did the 2017 transformer architecture rely on instead of recurrence?
- Convolutions
+ Attention
- Decision trees
- Expert rules
E: The paper's title says it all: Attention Is All You Need.

Q: Which technique turned raw pretrained language models into helpful assistants like ChatGPT?
- k-means clustering of a very large number of conversations
- Random forests
+ Instruction tuning and human feedback
E: Supervised instruction tuning plus reinforcement learning from human feedback (RLHF) taught models to follow instructions and give answers people prefer.
:::
