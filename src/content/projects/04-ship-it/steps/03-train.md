---
id: train
title: Train, choose a threshold, package it
file: service/train.py
xp: 70
minutes: 50
---
--- prompt
Training is the easy part. A production model also needs **a decision threshold that matches the business goal** and **a packaged, versioned artifact** that the service can load without guessing.

**The business goal.** The retention team phones customers predicted to churn and offers them a discount. Missing a churner is expensive; an extra call is cheap. So they want to catch **at least 70% of churners** (recall ≥ 0.7) and otherwise as few false alarms as possible. The default threshold of 0.5 ignores all of this.

1. **`choose_threshold(y_true, probabilities, min_recall=0.7)`**: try each distinct probability as a threshold, highest first. Flagging every probability ≥ t, return the **highest** t whose recall reaches `min_recall`. If none does, return the lowest probability.
2. **`train_model(records, seed=0, min_recall=0.7)`**:
   - shuffle with `np.random.default_rng(seed).permutation`, putting the first 20% (`len // 5`) aside for **validation** and the rest for training;
   - fit a `FeaturePipeline` **on the training part only**, then scikit-learn's `LogisticRegression(C=1.0, max_iter=1000)`;
   - score the validation part: pick the threshold there and compute AUC (`roc_auc_score`), precision and recall at that threshold (`precision_recall` is given);
   - return a JSON-ready **artifact**: `feature_names`, `pipeline` (its `to_dict()`), `model` (`coef` as a list and `intercept` as a float), `threshold`, and `metrics` (`auc`, `precision`, `recall`, `churn_rate`, `n_train`, `n_val`);
   - finally, add a `version`: the first 12 hex characters of the SHA-256 of `json.dumps(artifact, sort_keys=True)`. The same data and code always give the same version, and any change gives a new one, so every prediction can be traced to an exact model.
3. `save_artifact` and `load_artifact` are plain JSON.

**Why JSON and not pickle?** Loading a pickle can run code hidden inside it, so a tampered model file can take over your server. A JSON artifact is just numbers, and it's readable in code review.

--- starter
"""Train the churn model, choose a decision threshold, and package everything as one versioned JSON artifact."""
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .features import FeaturePipeline


def choose_threshold(y_true, probabilities, min_recall=0.7):
    """The highest threshold t such that flagging every probability >= t catches at least min_recall of
    the positives. A higher threshold means fewer false alarms, so take the highest one that's good enough."""
    # TODO
    raise NotImplementedError('choose_threshold')


def precision_recall(y_true, probabilities, threshold):
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(probabilities) >= threshold
    precision = float((flagged & y).sum() / max(1, flagged.sum()))
    recall = float((flagged & y).sum() / max(1, y.sum()))
    return precision, recall


def train_model(records, seed=0, min_recall=0.7):
    """Split 80/20 (shuffled with seed), fit the pipeline and a logistic regression on the training part,
    choose the threshold on the validation part, and return a JSON-ready artifact with a content-hash version."""
    # TODO
    raise NotImplementedError('train_model')


def save_artifact(artifact, path):
    with open(path, 'w') as f:
        json.dump(artifact, f, indent=2)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)

--- hint
For the threshold: `y = np.asarray(y_true).astype(bool)` and `p = np.asarray(probabilities, dtype=float)`. For each `t` in `sorted(set(p.tolist()), reverse=True)`, the recall is `(p >= t)[y].mean()`: the share of true churners flagged.

--- hint
In `train_model`: `order = np.random.default_rng(seed).permutation(len(records))`, `n_val = len(records) // 5`, `val = [records[i] for i in order[:n_val]]`, and the rest is `train`. Labels come from `r['churned']`. The pipeline ignores that key, because it only reads its own fields.

--- hint
Build the artifact dict without `version` first, then `artifact['version'] = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:12]`. Convert NumPy values to Python ones (`model.coef_[0].tolist()`, `float(...)`) so `json.dumps` works.

--- tests
import functools
import json

from data_gen import generate_customers
from service.train import choose_threshold, load_artifact, save_artifact, train_model


@functools.lru_cache(maxsize=None)
def trained(seed=0):
    return train_model(generate_customers(3000, seed=0), seed=seed)


def test_choose_threshold():
    y = [1, 0, 1, 1, 0, 0, 1, 0]
    p = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]
    assert choose_threshold(y, p, 0.7) == 0.6, 'at 0.6 three of the four churners are flagged'
    assert choose_threshold(y, p, 1.0) == 0.2
    assert choose_threshold(y, p, 0.25) == 0.9


def test_artifact_contents():
    a = trained()
    for key in ['feature_names', 'pipeline', 'model', 'threshold', 'metrics', 'version']:
        assert key in a, f'the artifact is missing "{key}"'
    assert len(a['model']['coef']) == len(a['feature_names'])
    assert isinstance(a['model']['intercept'], float) and len(a['version']) == 12
    json.dumps(a)


def test_the_model_is_good_enough():
    m = trained()['metrics']
    assert m['auc'] >= 0.75, f"validation AUC {m['auc']:.3f} is too low"
    assert m['recall'] >= 0.7 and 0 < m['precision'] <= 1
    assert m['n_val'] == 600 and m['n_train'] == 2400 and 0.05 < m['churn_rate'] < 0.4


def test_the_version_is_a_content_hash():
    assert train_model(generate_customers(3000, seed=0))['version'] == trained()['version'], 'same data and seed, same version'
    assert trained(seed=1)['version'] != trained()['version']


def test_save_and_load(tmp_path):
    path = str(tmp_path / 'model.json')
    save_artifact(trained(), path)
    assert load_artifact(path) == json.loads(json.dumps(trained()))
