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
    model = MLP(TEACHER_SIZES, seed=seed)
    return fit(model, data['X_train'], smooth_labels(data['y_train'], 10, eps), epochs=epochs, seed=seed)


def evaluate(model, data, temperature=DISTIL_T):
    """Everything to know about one trained network (see the step's instructions)."""
    y = data['y_test']
    z = model.logits(data['X_test'])
    probs = softmax(z)
    T = fit_temperature(model.logits(data['X_val']), data['y_val'])
    scaled = softmax(z / T)
    soft = distillation_targets(model.logits(data['X_train']), temperature)
    return {
        'accuracy': float(np.mean(probs.argmax(axis=1) == y)),
        'confidence': float(probs.max(axis=1).mean()),
        'ece': ece(probs, y),
        'nll': nll(probs, y),
        'temperature': T,
        'ece_scaled': ece(scaled, y),
        'wrong_entropy': wrong_class_entropy(soft, data['y_train']),
        'bins': reliability(probs, y),
        'bins_scaled': reliability(scaled, y),
    }


def student_accuracy(targets, data, temperature=1.0, seeds=STUDENT_SEEDS, epochs=EPOCHS):
    """The mean test accuracy of one student per seed s: MLP(STUDENT_SIZES, seed=s), trained with
    fit(..., epochs=epochs, seed=s, temperature=temperature) on these targets for the training images."""
    accs = []
    for s in seeds:
        student = fit(MLP(STUDENT_SIZES, seed=s), data['X_train'], targets, epochs=epochs, seed=s, temperature=temperature)
        accs.append(np.mean(student.logits(data['X_test']).argmax(axis=1) == data['y_test']))
    return float(np.mean(accs))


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
