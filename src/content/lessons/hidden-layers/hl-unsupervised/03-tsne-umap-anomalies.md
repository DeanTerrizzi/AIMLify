---
id: tsne-umap-anomalies
title: Visualising High Dimensions and Finding Anomalies
summary: t-SNE and UMAP for seeing structure in embeddings (and how to avoid misreading them), plus practical anomaly detection.
minutes: 18
xp: 70
tags: visualisation, t-sne, umap, anomaly detection
---

Two more unsupervised jobs come up constantly. **Visualising** high-dimensional data (embeddings, activations, user features) to see what's going on, and **anomaly detection**: finding the few strange points among millions of normal ones.

## t-SNE and UMAP

PCA preserves big, global directions of variance. **t-SNE** and **UMAP** instead preserve **neighbourhoods**: points that are close in the original space should stay close in the 2-D picture. That makes them excellent at revealing clusters in embeddings, such as the classes of an image model or the topics in a document collection.

Roughly, t-SNE converts distances into probabilities of being neighbours, then arranges the 2-D points so their neighbour probabilities match, using a heavy-tailed distribution in 2-D so clusters can spread apart. UMAP builds a graph of nearest neighbours and lays it out; it's faster and scales better. How much of the overall arrangement survives depends less on the method than on the starting layout: beginning from PCA helps both.

:::callout warning How to misread a t-SNE plot
- **Cluster sizes mean nothing.** t-SNE expands dense clusters and shrinks sparse ones.
- **Distances between clusters mean little.** Two clusters far apart on the plot may be close in the original space.
- **Results depend on settings** (perplexity, neighbours) and on the random seed. Run several.
- **Random noise can show "clusters"** at low perplexity.

Use these plots to generate hypotheses ("these two classes overlap, let's check"), never as evidence on their own.
:::

## Anomaly detection

Anomalies (fraud, failing machines, intrusions, data-pipeline bugs) are rare, varied and often unlabelled, which makes them hard to learn. Common approaches, from simplest up:

- **Statistical thresholds**: flag values many standard deviations from normal. Use **robust** statistics (the median and the median absolute deviation, MAD) so the outliers don't distort the baseline they're measured against.
- **Distance and density**: points far from their $k$ nearest neighbours, or in low-density regions (Local Outlier Factor).
- **Isolation Forest**: random splits isolate anomalies in fewer steps than normal points, because they're few and different. It's fast and a strong default for tabular data.
- **Reconstruction error**: train an autoencoder or PCA on normal data; anomalies reconstruct badly.
- **Supervised, if you can**: once you have even a few hundred labelled anomalies, a supervised classifier usually beats unsupervised methods.

Evaluate with whatever labels you have, using precision at the top-$k$ alerts, because a human usually reviews only the top of the list.

## The robust z-score

For a feature with median $m$ and median absolute deviation $\text{MAD} = \text{median}(|x_i - m|)$, the **modified z-score** is

$$M_i = \frac{0.6745\,(x_i - m)}{\text{MAD}},$$

and $|M_i| > 3.5$ is a common outlier flag. The constant makes $M$ comparable to an ordinary z-score for normal data. Unlike the mean and standard deviation, the median and MAD barely move when a few extreme values are present.

:::exercise
id: unsup-robust-outliers
title: Robust outlier flags
--- prompt
Write `robust_outliers(x, threshold=3.5)` returning a boolean array marking values whose modified z-score $|0.6745(x - \text{median})/\text{MAD}|$ exceeds `threshold`. If the MAD is 0, flag every value that differs from the median.
--- starter
import numpy as np

def robust_outliers(x, threshold=3.5):
    x = np.asarray(x, dtype=float)
    z = (x - x.mean()) / x.std()
    return np.abs(z) > threshold
--- solution
import numpy as np

def robust_outliers(x, threshold=3.5):
    x = np.asarray(x, dtype=float)
    m = np.median(x)
    mad = np.median(np.abs(x - m))
    if mad == 0:
        return x != m
    return np.abs(0.6745 * (x - m) / mad) > threshold
--- tests
import numpy as np
rng = np.random.default_rng(2)
x = np.concatenate([rng.normal(100, 5, 50), [400, 450, 500, 1000, 2000, 3000, 5000]])
flags = robust_outliers(x)
assert flags[-7:].all(), "All seven extreme values should be flagged"
assert flags[:50].sum() <= 1, "Normal values should rarely be flagged"
z = np.abs((x - x.mean()) / x.std())
assert (z[-7:] > 3.5).sum() < 7, "(For comparison: the ordinary z-score misses some, because the outliers inflate the standard deviation)"
assert list(robust_outliers([5, 5, 5, 9])) == [False, False, False, True], "With MAD = 0, flag anything that differs from the median"
assert list(robust_outliers([9, 9, 10, 10, 10, 11, 11, 15, 5])) == [False] * 9, "The median is 10 and the MAD is 1, so 15 and 5 each score 3.37: below the threshold"
assert list(robust_outliers([9, 9, 10, 10, 10, 11, 11, 15.5, 4.5])) == [False] * 7 + [True, True], "15.5 and 4.5 each score 3.71: flag unusually low values as well as high ones"
--- hint
`m = np.median(x)`, `mad = np.median(np.abs(x - m))`, then compare `|0.6745 (x − m) / mad|` with the threshold.
:::

:::quiz
Q: Two clusters are far apart in a t-SNE plot. What can you conclude?
- They are far apart in the original space
+ Very little on its own
- The model has overfit the two clusters
E: t-SNE preserves neighbourhoods, not global distances or cluster sizes.

Q: Why use the median and MAD instead of the mean and standard deviation for outlier detection?
+ Extreme values barely affect them
- They are faster to compute, which matters when there are many points
- They only work on normal data
E: Outliers can hide themselves by inflating the mean and standard deviation, which aren't robust.

Q: What is the intuition behind Isolation Forest?
+ Random splits isolate anomalies quickly
- Anomalies form their own dense cluster, far from the rest
- It reconstructs each point from its neighbours
E: Anomalies are few and different. Short average path length in random trees means easy to isolate, which means unusual.

Q: You have 500 labelled fraud cases and millions of normal transactions. What is usually the strongest approach?
+ A supervised classifier trained on the labels
- Unsupervised t-SNE clustering, which doesn't need any labels at all
- Ignore the labels and use a z-score
E: Even modest numbers of labels give a supervised model a big advantage. Judge it by precision at the top of the alert list.
:::
