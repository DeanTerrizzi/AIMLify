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
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(probabilities, dtype=float)
    for t in sorted(set(p.tolist()), reverse=True):
        if (p >= t)[y].mean() >= min_recall:
            return float(t)
    return float(p.min())


def precision_recall(y_true, probabilities, threshold):
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(probabilities) >= threshold
    precision = float((flagged & y).sum() / max(1, flagged.sum()))
    recall = float((flagged & y).sum() / max(1, y.sum()))
    return precision, recall


def train_model(records, seed=0, min_recall=0.7):
    """Split 80/20 (shuffled with seed), fit the pipeline and a logistic regression on the training part,
    choose the threshold on the validation part, and return a JSON-ready artifact with a content-hash version."""
    order = np.random.default_rng(seed).permutation(len(records))
    n_val = len(records) // 5
    val = [records[i] for i in order[:n_val]]
    train = [records[i] for i in order[n_val:]]
    pipeline = FeaturePipeline().fit(train)
    y_train = np.array([r['churned'] for r in train])
    y_val = np.array([r['churned'] for r in val])
    model = LogisticRegression(C=1.0, max_iter=1000).fit(pipeline.transform(train), y_train)
    p_val = model.predict_proba(pipeline.transform(val))[:, 1]
    threshold = choose_threshold(y_val, p_val, min_recall)
    precision, recall = precision_recall(y_val, p_val, threshold)
    artifact = {
        'feature_names': pipeline.feature_names,
        'pipeline': pipeline.to_dict(),
        'model': {'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])},
        'threshold': threshold,
        'metrics': {
            'auc': float(roc_auc_score(y_val, p_val)),
            'precision': precision,
            'recall': recall,
            'churn_rate': float(y_train.mean()),
            'n_train': len(train),
            'n_val': len(val),
        },
    }
    artifact['version'] = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:12]
    return artifact


def save_artifact(artifact, path):
    with open(path, 'w') as f:
        json.dump(artifact, f, indent=2)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)
