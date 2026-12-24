---
topic: deep-learning
---

:::problem
id: dl-dense-params
title: Parameters in a Dense Layer
difficulty: 1
tags: parameters, mlp
answer: 784*256 + 256
tolerance: 0
source: Classic
--- prompt
A fully connected layer maps a 784-dimensional input (a flattened 28 × 28 image) to 256 units, with a bias for each unit. How many parameters does it have?
--- hint
One weight per input–output pair, plus one bias per output.
--- solution
$784 \times 256 + 256 = 200{,}960$ parameters.
:::

:::problem
id: dl-conv-params
title: Parameters in a Convolution
difficulty: 1
tags: cnn, parameters
answer: 3*3*64*128 + 128
tolerance: 0
source: Classic
--- prompt
A 3 × 3 convolution takes 64 input channels to 128 output channels, with biases. How many parameters does it have?
--- hint
Each output channel has a $3 \times 3 \times 64$ kernel and one bias.
--- solution
$3 \times 3 \times 64 \times 128 + 128 = 73{,}856$. Note it doesn't depend on the image size: weight sharing is why convolutions are so parameter-efficient.
:::

:::problem
id: dl-conv-output-size
title: Output Size of a Strided Convolution
difficulty: 1
tags: cnn, shapes
answer: 112
tolerance: 0
source: Classic
--- prompt
A 224 × 224 image goes through a 7 × 7 convolution with stride 2 and padding 3 (the first layer of a classic ResNet). What is the output's height?
--- hint
Output size $= \lfloor (n + 2p - k)/s \rfloor + 1$.
--- solution
$\lfloor (224 + 6 - 7)/2 \rfloor + 1 = \lfloor 111.5 \rfloor + 1 = 112$.
:::

:::problem
id: dl-receptive-field
title: Stacked 3×3 Convolutions
difficulty: 2
tags: cnn, receptive field
answer: 7
tolerance: 0
source: Classic
--- prompt
Three 3 × 3 convolutions with stride 1 are stacked. How wide is the receptive field of one output pixel, in input pixels?
--- hint
Each additional 3 × 3 layer with stride 1 widens the receptive field by 2.
--- solution
$3 \to 5 \to 7$: a $7 \times 7$ receptive field. Three stacked $3 \times 3$ layers see as much as one $7 \times 7$ layer but with fewer parameters ($27C^2$ versus $49C^2$) and more nonlinearities, an insight behind the VGG networks.
:::

:::problem
id: dl-he-init
title: He Initialisation
difficulty: 2
tags: initialisation, relu
answer: sqrt(2/512)
tolerance: 0.5%
source: He et al. (2015)
--- prompt
A ReLU layer has 512 inputs. With He (Kaiming) initialisation, what standard deviation should the normally distributed weights have?
--- hint
He initialisation uses variance $2/\text{fan\_in}$ to compensate for ReLU zeroing half its inputs.
--- solution
Variance $2/512$, so standard deviation $\sqrt{2/512} = 0.0625$. This keeps activation variance roughly constant from layer to layer, so signals neither explode nor vanish in deep ReLU networks.
:::

:::problem
id: dl-fix-vanishing
title: Training a Very Deep Network
difficulty: 1
tags: vanishing gradients, architecture
source: Classic
--- prompt
A 50-layer network with sigmoid activations barely trains: the early layers' gradients are tiny. Which combination of changes is most likely to fix it?
--- choices
+ ReLU activations, residual connections and normalisation
- A larger learning rate, to make up for the gradients being so small
- More sigmoid layers, so that the early ones have more to learn from
- Removing the bias terms, which push the sigmoids towards saturation
--- hint
What shrinks the gradient at every layer, and what gives it a shortcut?
--- solution
Sigmoid derivatives are at most 0.25, so gradients shrink geometrically with depth. ReLU-family activations have derivative 1 for positive inputs; residual connections give gradients an identity path around each block; normalisation keeps activations in a healthy range. Together they make networks with hundreds of layers trainable.
:::

:::problem
id: dl-batchnorm-inference
title: BatchNorm at Inference Time
difficulty: 2
tags: normalisation, batchnorm
source: Classic
--- prompt
A model with batch normalisation gives different predictions for the same input depending on what else is in the batch, but only in your serving code. What's the likely bug?
--- choices
+ The model is still in training mode, so it uses the batch's statistics
- Batch normalisation can't be used at inference, so the layers should have been removed
- The learning rate is too high
- The inputs need to be shuffled
--- hint
What statistics should batch normalisation use when serving?
--- solution
During training, batch norm uses each mini-batch's mean and variance and updates running averages. At inference it must use those running averages (in PyTorch, call `model.eval()`). Otherwise predictions depend on the batch composition. Layer normalisation, used in transformers, doesn't have this issue because it normalises within each example.
:::

:::problem
id: dl-adam-bias-correction
title: Adam's Bias Correction
difficulty: 3
tags: optimisers, adam
answer: 1/(1 - 0.999^10)
tolerance: 0.5%
source: Kingma and Ba (2014)
--- prompt
Adam's second-moment estimate starts at zero and uses $\beta_2 = 0.999$. After 10 steps, by what factor does bias correction scale it up?
--- hint
The corrected estimate is $\hat v_t = v_t / (1 - \beta_2^t)$.
--- solution
$1/(1 - 0.999^{10}) \approx 1/0.00996 \approx 100.5$. Early on, the moving average is heavily biased towards its zero initialisation, and without correction the denominator $\sqrt{v_t}$ would be far too small, making the early steps several times too large. The factor approaches 1 after a few thousand steps.
:::

:::problem
id: dl-inverted-dropout
title: Scaling in Dropout
difficulty: 2
tags: dropout, regularisation
source: Classic
--- prompt
With "inverted" dropout and keep probability 0.8, what happens to the kept activations during training, and what happens at test time?
--- choices
+ Training: kept activations are multiplied by 1/0.8. Test: no dropout and no scaling.
- Training: no scaling. Test: activations are multiplied by 0.8.
- Training and test: activations are multiplied by 0.8.
- Training: activations are multiplied by 0.8. Test: dropout stays on.
--- hint
The goal is for the expected activation to match between training and test.
--- solution
Dividing the kept activations by the keep probability during training leaves each one's expected value unchanged, so the network can be used as it is at test time, with dropout off. (The original formulation multiplied the weights by the keep probability at test time instead; the inverted form is what frameworks implement.)
:::

:::problem
id: dl-overfit-one-batch
title: The First Debugging Step
difficulty: 1
tags: debugging, training
source: Classic
--- prompt
You've written a new model and training loop, and the loss decreases very slowly. What's a good first diagnostic?
--- choices
- Train on the full dataset for a week
+ Try to overfit a single small batch: the loss should go to nearly zero
- Add more layers
- Switch to a different dataset
--- hint
A healthy model should be able to memorise a handful of examples.
--- solution
If the model can't drive the loss to near zero on one small batch, something is broken: labels misaligned with inputs, a wrong loss, gradients not flowing, a missing `zero_grad`, a learning rate that's far off. This test takes seconds and catches most pipeline bugs before you spend real compute.
:::

:::problem
id: dl-activation-memory
title: Memory for One Activation Tensor
difficulty: 2
tags: memory, activations
answer: 32*2048*4096*2/2^30
tolerance: 0.5%
source: AIMLify
--- prompt
A transformer processes a batch of 32 sequences of 2,048 tokens with hidden size 4,096, storing activations in 16-bit precision. How many GiB ($2^{30}$ bytes) does a **single** activation tensor of shape (batch, sequence, hidden) occupy?
--- hint
Multiply the number of elements by 2 bytes.
--- solution
$32 \times 2048 \times 4096 \times 2 = 2^{29}$ bytes $= 0.5$ GiB. A layer saves several such tensors for the backward pass, and a model has dozens of layers, which is why activation memory dominates long-context training and why activation checkpointing exists.
:::

:::problem
id: dl-llama-style-params
title: Count a 7B Model's Parameters
difficulty: 4
tags: parameters, transformers, architecture
answer: 32*(4*4096^2 + 3*4096*11008 + 2*4096) + 2*32000*4096 + 4096
tolerance: 0.1%
source: AIMLify
--- prompt
A Llama-style decoder has 32 layers and model dimension 4,096. Each layer has four $4096 \times 4096$ attention projections (no biases), a SwiGLU MLP with three matrices of size $4096 \times 11008$, and two RMSNorm weight vectors of length 4,096. There's one more RMSNorm at the end, and a 32,000-token vocabulary with **separate** (untied) input embedding and output matrices. How many parameters does it have in total?
--- hint
Per layer: attention $4d^2$, MLP $3 \times d \times 11008$, norms $2d$. Then add both $V \times d$ matrices and the final norm.
--- hint
Per layer that's $67{,}108{,}864 + 135{,}266{,}304 + 8{,}192$.
--- solution
Per layer: $4 \times 4096^2 = 67{,}108{,}864$ (attention) $+ 3 \times 4096 \times 11008 = 135{,}266{,}304$ (MLP) $+ 8{,}192$ (norms) $= 202{,}383{,}360$. Times 32 layers: $6{,}476{,}267{,}520$. The two vocabulary matrices add $2 \times 32{,}000 \times 4{,}096 = 262{,}144{,}000$, and the final norm 4,096.

**Total: 6,738,415,616**, the "7B" of a 7B model. The SwiGLU MLP's hidden size of about $\tfrac83 d$ (rounded up) keeps its three matrices at roughly the cost of a classic $4d$ two-matrix MLP, and two thirds of the parameters sit in the MLPs.
:::
