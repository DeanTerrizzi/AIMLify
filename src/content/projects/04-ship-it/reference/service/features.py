"""One feature pipeline, fitted once on training data and used unchanged at serving time."""
import numpy as np

NUMERIC = ['tenure_months', 'monthly_fee', 'sessions_per_week', 'support_tickets', 'last_login_days']
CATEGORICAL = ['plan', 'country', 'payment_method']
OPTIONAL = ['last_login_days']  # these get a "missing" indicator column


class FeaturePipeline:
    def fit(self, records):
        """Learn medians (for filling gaps), means and standard deviations, and the known categories."""
        self.medians, self.means, self.stds, self.categories = {}, {}, {}, {}
        for f in NUMERIC:
            present = [r[f] for r in records if r.get(f) is not None]
            self.medians[f] = float(np.median(present))
            filled = np.array([r[f] if r.get(f) is not None else self.medians[f] for r in records], dtype=float)
            self.means[f] = float(filled.mean())
            std = float(filled.std())
            self.stds[f] = std if std > 0 else 1.0
        for f in CATEGORICAL:
            self.categories[f] = sorted({r[f] for r in records})
        return self

    @property
    def feature_names(self):
        names = list(NUMERIC) + [f'{f}_missing' for f in OPTIONAL]
        for f in CATEGORICAL:
            names += [f'{f}={c}' for c in self.categories[f]] + [f'{f}=other']
        return names

    def transform(self, records):
        """One row per record, in feature_names order: standardised numbers, missing flags, one-hot categories."""
        rows = []
        for r in records:
            row = []
            for f in NUMERIC:
                value = r.get(f)
                row.append(((value if value is not None else self.medians[f]) - self.means[f]) / self.stds[f])
            row += [1.0 if r.get(f) is None else 0.0 for f in OPTIONAL]
            for f in CATEGORICAL:
                known = self.categories[f]
                row += [1.0 if r.get(f) == c else 0.0 for c in known]
                row.append(0.0 if r.get(f) in known else 1.0)
            rows.append(row)
        return np.array(rows, dtype=float).reshape(len(records), len(self.feature_names))

    def to_dict(self):
        return {'medians': self.medians, 'means': self.means, 'stds': self.stds, 'categories': self.categories}

    @classmethod
    def from_dict(cls, state):
        pipeline = cls()
        pipeline.medians, pipeline.means, pipeline.stds = dict(state['medians']), dict(state['means']), dict(state['stds'])
        pipeline.categories = {k: list(v) for k, v in state['categories'].items()}
        return pipeline
