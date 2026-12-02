---
id: features
title: One feature pipeline for training and serving
file: service/features.py
xp: 60
minutes: 45
---
--- prompt
One of the most common ways production models quietly fail is **training–serving skew**: features computed one way in the training notebook and a slightly different way in the live service. The cure is boring and effective. Write **one** pipeline, fit it on training data, save what it learned, and run the *same code* with the *same saved state* at serving time.

**`FeaturePipeline.fit(records)`** learns, from the training records only:
- for each `NUMERIC` field, the **median** of the values present (used to fill gaps), then the **mean** and population **standard deviation** after filling (use 1.0 if the std is 0, so a constant column can't divide by zero);
- for each `CATEGORICAL` field, the **sorted** list of categories seen.

It returns `self`.

**`transform(records)`** turns records into a NumPy matrix with one row per record, in the column order of `feature_names` (given):
1. standardised numbers, $(x - \text{mean})/\text{std}$, with missing values filled by the training median *first*;
2. a **missing flag** for each `OPTIONAL` field: 1.0 when it's absent or `None`. Sometimes "we don't know when they last logged in" is itself predictive;
3. one-hot columns for each categorical field's known categories, then an **`=other`** column for anything new. A brand-new country must not crash the service or be silently ignored.

`transform` must never re-fit: serving-time data must not change what the pipeline learned.

**`to_dict()` / `from_dict(state)`** save and restore the learned state as plain JSON-friendly values (dicts, lists, floats), so it can travel inside the model artifact.

--- starter
"""One feature pipeline, fitted once on training data and used unchanged at serving time."""
import numpy as np

NUMERIC = ['tenure_months', 'monthly_fee', 'sessions_per_week', 'support_tickets', 'last_login_days']
CATEGORICAL = ['plan', 'country', 'payment_method']
OPTIONAL = ['last_login_days']  # these get a "missing" indicator column


class FeaturePipeline:
    def fit(self, records):
        """Learn medians (for filling gaps), means and standard deviations, and the known categories."""
        # TODO: self.medians, self.means, self.stds (dicts by field) and self.categories (field → sorted list)
        raise NotImplementedError('fit')

    @property
    def feature_names(self):
        names = list(NUMERIC) + [f'{f}_missing' for f in OPTIONAL]
        for f in CATEGORICAL:
            names += [f'{f}={c}' for c in self.categories[f]] + [f'{f}=other']
        return names

    def transform(self, records):
        """One row per record, in feature_names order: standardised numbers, missing flags, one-hot categories."""
        # TODO
        raise NotImplementedError('transform')

    def to_dict(self):
        # TODO
        raise NotImplementedError('to_dict')

    @classmethod
    def from_dict(cls, state):
        # TODO: a new pipeline with the saved state
        raise NotImplementedError('from_dict')

--- hint
In `fit`, for each numeric field: `present = [r[f] for r in records if r.get(f) is not None]`, `median = float(np.median(present))`, then an array of the values with gaps filled by the median, from which you take `.mean()` and `.std()`. Store plain Python floats with `float(...)`: NumPy floats don't always survive a trip through JSON.

--- hint
Build each row as a Python list in exactly the `feature_names` order, then convert with `np.array(rows, dtype=float)`. For a categorical field, add `[1.0 if r.get(f) == c else 0.0 for c in known]` and then a single "other" value that's 1.0 only when the value isn't among the known categories.

--- hint
`to_dict` can return `{'medians': ..., 'means': ..., 'stds': ..., 'categories': ...}`. `from_dict` creates `pipeline = cls()` and sets those four attributes from the state, copying the dicts and lists so the pipeline doesn't share them with the caller.

--- tests
import json

import numpy as np

from data_gen import generate_customers
from service.features import NUMERIC, FeaturePipeline

TRAIN = [{k: v for k, v in r.items() if k != 'churned'} for r in generate_customers(500, seed=3)]


def fitted():
    return FeaturePipeline().fit(TRAIN)


def test_feature_names_and_shape():
    p = fitted()
    names = p.feature_names
    assert names[:5] == NUMERIC and names[5] == 'last_login_days_missing'
    assert 'plan=basic' in names and 'country=other' in names and p.categories['plan'] == ['basic', 'plus', 'pro']
    assert p.transform(TRAIN).shape == (500, len(names))


def test_training_columns_are_standardised():
    X = fitted().transform(TRAIN)
    assert np.allclose(X[:, :5].mean(axis=0), 0, atol=1e-9) and np.allclose(X[:, :5].std(axis=0), 1)


def test_one_hot_and_new_categories():
    p = fitted()
    names = p.feature_names
    x = p.transform([dict(TRAIN[0], country='MX', plan='pro')])[0]
    country = [i for i, n in enumerate(names) if n.startswith('country=')]
    assert x[names.index('country=other')] == 1.0 and x[country].sum() == 1.0, 'an unseen country goes to the "other" column'
    assert x[names.index('plan=pro')] == 1.0 and x[names.index('plan=basic')] == 0.0


def test_missing_values_use_the_median_and_a_flag():
    p = fitted()
    names = p.feature_names
    x = p.transform([dict(TRAIN[0], last_login_days=None)])[0]
    assert x[names.index('last_login_days_missing')] == 1.0
    expected = (p.medians['last_login_days'] - p.means['last_login_days']) / p.stds['last_login_days']
    assert np.isclose(x[NUMERIC.index('last_login_days')], expected)
    assert p.transform([TRAIN[0]])[0][names.index('last_login_days_missing')] == 0.0


def test_transform_never_refits():
    p = fitted()
    before = json.dumps(p.to_dict(), sort_keys=True)
    p.transform([dict(TRAIN[0], monthly_fee=999.0, country='JP')] * 50)
    assert json.dumps(p.to_dict(), sort_keys=True) == before


def test_round_trip_through_json():
    p = fitted()
    q = FeaturePipeline.from_dict(json.loads(json.dumps(p.to_dict())))
    assert np.array_equal(q.transform(TRAIN[:20]), p.transform(TRAIN[:20]))


def test_a_constant_column_does_not_divide_by_zero():
    same = [dict(r, support_tickets=2) for r in TRAIN[:50]]
    X = FeaturePipeline().fit(same).transform(same)
    assert np.all(np.isfinite(X)) and np.allclose(X[:, NUMERIC.index('support_tickets')], 0)
