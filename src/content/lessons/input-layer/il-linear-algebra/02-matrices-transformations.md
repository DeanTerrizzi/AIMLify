---
id: matrices-transformations
title: Matrices as Transformations
summary: What a matrix does to space, matrix multiplication as composition, shapes in neural-network layers, determinants and inverses.
minutes: 18
xp: 60
tags: linear algebra, matrices, shapes
---

A matrix is a grid of numbers, but that's the least useful way to think about it. A better picture: **a matrix is a machine that moves vectors**. A neural-network layer, a rotation of an image and a projection of 768-dimensional embeddings down to 2 dimensions are all matrices acting on vectors.

## What a matrix does

Multiply a matrix $A$ by a vector $x$ and you get a new vector $Ax$. The columns of $A$ tell you where the basis vectors land:

$$\begin{gathered} A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}, \\[0.6em] A\begin{pmatrix}1\\0\end{pmatrix} = \begin{pmatrix}a\\c\end{pmatrix}, \qquad A\begin{pmatrix}0\\1\end{pmatrix} = \begin{pmatrix}b\\d\end{pmatrix}. \end{gathered}$$

Because $A$ is linear, knowing where the basis vectors go tells you where *everything* goes: $Ax$ is $x_1$ times the first column plus $x_2$ times the second. Drag the numbers below and watch the plane stretch, rotate, shear and flatten.

:::widget matrix-transform
:::

## Matrix multiplication is composition

Applying $B$ and then $A$ is the single matrix $AB$. That's why the order matters ($AB \neq BA$ in general): rotating then stretching is not stretching then rotating.

The shape rule is the one you'll use every day:

$$(m \times k)\,(k \times n) \to (m \times n).$$

The inner dimensions must match, and they disappear. Each entry of the result is a dot product of a row of the left matrix with a column of the right one.

## Shapes inside a neural network

A dense layer with 784 inputs and 128 outputs applied to a batch of 32 examples is:

$$\underbrace{X}_{32 \times 784}\;\underbrace{W}_{784 \times 128} + \underbrace{b}_{128} \;=\; \underbrace{H}_{32 \times 128}.$$

The bias broadcasts across the batch. That one line is most of the computation in many networks, and it's why GPUs, which are built for big matrix multiplies, made deep learning practical. (PyTorch stores the weight as `out × in` and computes $XW^\top$; same idea, transposed.)

:::callout interview Interview insight
"What's the shape at each step?" is one of the most common ML coding interview questions, and getting shapes right is most of debugging real models. AIMLify's Tensor Shape Sprint drills exactly this.
:::

## Determinant: how area scales

For a 2 × 2 matrix, $\det A = ad - bc$ is the factor by which $A$ scales areas. A negative determinant means the transformation also flips orientation (like a mirror). A determinant of **zero** means the plane is squashed onto a line or a point: information is lost and no matrix can undo it.

## Inverse and rank

If $\det A \neq 0$, an **inverse** $A^{-1}$ undoes $A$: $A^{-1}A = I$. The **rank** of a matrix is the dimension of the space it can reach. A rank-deficient matrix loses dimensions, and rank shows up all over ML:

- In linear regression, $X^\top X$ is not invertible when features are perfectly collinear (say, a column of prices in dollars and the same prices in cents).
- **Low-rank** factorisations compress big matrices; LoRA fine-tunes a giant model by learning a low-rank update to its weights.

:::callout tip In code, solve instead of invert
To solve $Ax = b$, call `np.linalg.solve(A, b)` rather than computing `np.linalg.inv(A) @ b`. It's faster and more numerically accurate.
:::

:::quiz
Q: A has shape (32, 784) and W has shape (784, 128). What is the shape of A @ W? Answer with the number of columns.
= 128
E: (m × k)(k × n) → (m × n), so the result is 32 × 128.

Q: What does a matrix with determinant 0 do to the plane?
- Rotates it by 90° without changing any area
+ Collapses it onto a line or a point
- Leaves every point exactly where it was
- Doubles every area, and keeps the shapes
E: Areas get multiplied by 0, so the image is lower-dimensional and the map can't be undone.

Q: Where does the matrix [[2, 1], [0, 3]] send the vector (1, 0)?
+ (2, 0)
- (1, 0)
- (2, 1)
- (0, 3)
E: A·e₁ is the first column of A, which is (2, 0).

Q: Which statements about matrix multiplication are true? (Select all that apply.)
+ AB means "apply B, then A"
+ In general AB ≠ BA
- Any two matrices can be multiplied
+ Each entry of AB is a dot product of a row of A with a column of B
E: The inner dimensions must match, so not every pair can be multiplied.
:::
