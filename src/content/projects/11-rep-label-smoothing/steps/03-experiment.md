---
id: experiment
title: Smooth, scale and distil
file: experiment.py
kind: run
run: experiment.py
xp: 80
minutes: 40
timeout: 900
---
--- prompt
The experiment trains a 64-256-10 teacher at five amounts of label smoothing, from $\varepsilon = 0$ to $0.3$, and measures each one. Then it distils two of the teachers, the unsmoothed one and the one with $\varepsilon = 0.1$, into small 64-32-10 students, and trains the same students on the true labels alone for comparison.

`main` and the plot are written. Write:

1. **`train_teacher(eps, data, seed=SEED, epochs=EPOCHS)`**: a fresh `MLP(TEACHER_SIZES, seed=seed)` trained with `fit(model, X_train, targets, epochs=epochs, seed=seed)` on `smooth_labels(y_train, 10, eps)`. `fit` returns the model.
2. **`evaluate(model, data, temperature=DISTIL_T)`** returns a dict with:
   - `accuracy`, `confidence` (the mean top probability), `ece` and `nll` on the **test** set;
   - `temperature`, fitted with `fit_temperature` on the **validation** set's logits and labels, and `ece_scaled`, the test ECE of $\text{softmax}(z / T)$;
   - `wrong_entropy`: `wrong_class_entropy` of the model's distillation targets for the **training** images at `temperature`, which is exactly what a student would learn from;
   - `bins` and `bins_scaled`: `reliability` of the test predictions before and after temperature scaling, for the plot.
3. **`student_accuracy(targets, data, temperature=1.0, seeds=STUDENT_SEEDS, epochs=EPOCHS)`**: for each seed `s`, train `MLP(STUDENT_SIZES, seed=s)` with `fit(student, X_train, targets, epochs=epochs, seed=s, temperature=temperature)`, and return the mean of the students' test accuracies. One student's accuracy is noisy, and averaging three seeds gives a steadier comparison.

Press **Run experiment.py**. It takes about ten seconds. The left panel of `results/calibration.png` is a **reliability diagram**: points below the diagonal mean the network was more confident than it was accurate.
--- starter
"""Label smoothing, calibration and distillation (Müller, Kornblith and Hinton, 2019).

    python experiment.py    # about ten seconds; writes results/results.json and results/calibration.png
"""
import json
import os

import numpy as np

from smoothing import (MLP, distillation_targets, ece, fit, fit_temperature, load_noisy_digits, nll, reliability,
                       smooth_labels, softmax, wrong_class_entropy)

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer runs and epochs for automated checks
EPSILONS = [0.0, 0.05, 0.1] if QUICK else [0.0, 0.05, 0.1, 0.2, 0.3]
EPOCHS = 60 if QUICK else 150
TEACHER_SIZES = (64, 256, 10)
STUDENT_SIZES = (64, 32, 10)
TEACHER_EPS = 0.1  # the smoothed teacher used for distillation
DISTIL_T = 4.0
STUDENT_SEEDS = (1, 2, 3)
SEED = 0


def train_teacher(eps, data, seed=SEED, epochs=EPOCHS):
    """A fresh MLP(TEACHER_SIZES, seed=seed), trained with fit(..., epochs=epochs, seed=seed) on the training labels
    smoothed by eps."""
    # TODO
    raise NotImplementedError('train_teacher')


def evaluate(model, data, temperature=DISTIL_T):
    """Everything to know about one trained network (see the step's instructions)."""
    # TODO
    raise NotImplementedError('evaluate')


def student_accuracy(targets, data, temperature=1.0, seeds=STUDENT_SEEDS, epochs=EPOCHS):
    """The mean test accuracy of one student per seed s: MLP(STUDENT_SIZES, seed=s), trained with
    fit(..., epochs=epochs, seed=s, temperature=temperature) on these targets for the training images."""
    # TODO
    raise NotImplementedError('student_accuracy')


def plot(teachers, path='results/calibration.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    base = teachers[0]
    best = min(teachers[1:], key=lambda t: t['ece'])
    fig, (rel, sweep) = plt.subplots(1, 2, figsize=(9.5, 4))
    rel.plot([0, 1], [0, 1], ':', color='grey', label='perfectly calibrated')
    for bins, label, style in ((base['bins'], 'no smoothing', '-o'), (base['bins_scaled'], 'no smoothing, temperature-scaled', '--s'),
                               (best['bins'], f"smoothing, ε = {best['eps']:g}", '-^')):
        rel.plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], style, label=label)
    rel.set(xlabel='confidence', ylabel='accuracy', title='Reliability on the test set', xlim=(0, 1), ylim=(0, 1))
    rel.legend(fontsize=8, loc='upper left')
    eps = [t['eps'] for t in teachers]
    sweep.axhline(0, color='grey', lw=0.6)
    sweep.plot(eps, [100 * t['ece'] for t in teachers], '-o', label='calibration error (ECE)')
    sweep.plot(eps, [100 * (t['confidence'] - t['accuracy']) for t in teachers], '--s', label='confidence minus accuracy')
    sweep.axhline(100 * base['ece_scaled'], color='C2', ls=':', label='ECE after temperature scaling, ε = 0')
    sweep.set(xlabel='label smoothing ε', ylabel='percentage points', title='Too sure, then not sure enough')
    sweep.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    data = load_noisy_digits()
    teachers, models = [], {}
    for eps in EPSILONS:
        models[eps] = train_teacher(eps, data)
        r = {'eps': eps, **evaluate(models[eps], data)}
        teachers.append(r)
        print(f"ε = {eps:<4g}  accuracy {r['accuracy']:.3f}  confidence {r['confidence']:.3f}  "
              f"ECE {r['ece']:.3f}, {r['ece_scaled']:.3f} after temperature scaling")
    students = {}
    for name, eps in (('unsmoothed_teacher', 0.0), ('smoothed_teacher', TEACHER_EPS)):
        soft = distillation_targets(models[eps].logits(data['X_train']), DISTIL_T)
        students[name] = student_accuracy(soft, data, temperature=DISTIL_T)
    students['hard_labels'] = student_accuracy(smooth_labels(data['y_train'], 10, 0.0), data)
    for name, acc in students.items():
        print(f"student taught by {name.replace('_', ' ')}: test accuracy {acc:.3f}")
    out = {'teachers': teachers, 'students': students, 'student_teacher_eps': TEACHER_EPS, 'distil_temperature': DISTIL_T,
           'teacher_sizes': list(TEACHER_SIZES), 'student_sizes': list(STUDENT_SIZES), 'n_train': len(data['y_train']),
           'epochs': EPOCHS, 'quick': QUICK}
    with open('results/results.json', 'w') as f:
        json.dump(out, f, indent=1)
    plot(teachers)


if __name__ == '__main__':
    main()
--- hint
`evaluate` needs three sets of logits: `model.logits(data['X_test'])` for the test numbers, `model.logits(data['X_val'])` to fit the temperature, and `model.logits(data['X_train'])` for the distillation targets.
--- hint
Make every number a plain Python `float` (wrap NumPy results in `float(...)`) so the results can be saved as JSON. `ece`, `nll` and `fit_temperature` already return floats.
--- tests
import json
import os

import numpy as np
import pytest

from experiment import evaluate, student_accuracy, train_teacher
from smoothing import MLP, distillation_targets, ece, fit, fit_temperature, load_noisy_digits, smooth_labels, softmax, wrong_class_entropy

DATA = load_noisy_digits()


def test_train_teacher_uses_smoothed_labels():
    a = train_teacher(0.2, DATA, seed=0, epochs=3)
    b = fit(MLP((64, 256, 10), seed=0), DATA['X_train'], smooth_labels(DATA['y_train'], 10, 0.2), epochs=3, seed=0)
    assert np.allclose(a.logits(DATA['X_test'][:20]), b.logits(DATA['X_test'][:20]))


def test_evaluate():
    model = train_teacher(0.0, DATA, seed=0, epochs=5)
    r = evaluate(model, DATA)
    assert {'accuracy', 'confidence', 'ece', 'nll', 'temperature', 'ece_scaled', 'wrong_entropy', 'bins', 'bins_scaled'} <= set(r)
    z = model.logits(DATA['X_test'])
    assert abs(r['ece'] - ece(softmax(z), DATA['y_test'])) < 1e-12
    assert abs(r['confidence'] - softmax(z).max(axis=1).mean()) < 1e-12
    T = fit_temperature(model.logits(DATA['X_val']), DATA['y_val'])
    assert r['temperature'] == T, 'fit the temperature on the validation set, never on the test set'
    assert abs(r['ece_scaled'] - ece(softmax(z / T), DATA['y_test'])) < 1e-12
    soft = distillation_targets(model.logits(DATA['X_train']), 4.0)
    assert abs(r['wrong_entropy'] - wrong_class_entropy(soft, DATA['y_train'])) < 1e-12, 'measure the distillation targets: the training images at the distillation temperature'
    assert sum(b['count'] for b in r['bins']) == len(DATA['y_test'])
    json.dumps(r)


def test_student_accuracy():
    targets = smooth_labels(DATA['y_train'], 10, 0.0)
    got = student_accuracy(targets, DATA, temperature=2.0, seeds=(1, 2), epochs=3)
    accs = []
    for s in (1, 2):
        student = fit(MLP((64, 32, 10), seed=s), DATA['X_train'], targets, epochs=3, seed=s, temperature=2.0)
        accs.append(np.mean(student.logits(DATA['X_test']).argmax(axis=1) == DATA['y_test']))
    assert abs(got - np.mean(accs)) < 1e-12, 'one student per seed, each with MLP(STUDENT_SIZES, seed=s) and fit(..., seed=s), then the mean'


def test_the_experiment_ran():
    if not os.path.exists('results/results.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/results.json') as f:
        data = json.load(f)
    eps = [t['eps'] for t in data['teachers']]
    assert 0.0 in eps and data['student_teacher_eps'] in eps
    assert {'unsmoothed_teacher', 'smoothed_teacher', 'hard_labels'} <= set(data['students'])
    assert os.path.exists('results/calibration.png')
