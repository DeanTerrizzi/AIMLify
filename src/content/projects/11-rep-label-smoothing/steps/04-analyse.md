---
id: analyse
title: When did smoothing help?
file: analyse.py
kind: run
run: analyse.py
xp: 70
minutes: 35
---
--- prompt
The claims to test:

1. Without smoothing, a network that memorises its training set is **overconfident** on new data (Guo and others, 2017).
2. Label smoothing **calibrates** the network (Müller and others, 2019).
3. **Temperature scaling** calibrates about as well, after training, with a single number.
4. Label smoothing **doesn't cost accuracy**. Szegedy and others introduced it to *improve* accuracy.
5. Smoothing spreads a teacher's **wrong-class probabilities more evenly**, erasing which classes look alike.
6. So a smoothed teacher makes **worse students**. Müller and others found this even when the smoothed teacher was the more accurate one.

`report` is written. Write **`verdict(data)`**. Sort the teachers by `eps`: the first is the unsmoothed `base` and the rest are `smoothed`. Let `best` be the smoothed teacher with the lowest `ece`, and `teacher` the one whose `eps` equals `data['student_teacher_eps']`. Return:

- `base_accuracy`, `base_confidence` and `base_ece`, and `scaled_ece`, the base's `ece_scaled`;
- `best_eps`, `best_ece` and `best_accuracy` from `best`, and `student_gap`, the mean accuracy of the unsmoothed teacher's students minus the smoothed teacher's;
- six booleans: `baseline_overconfident` (confidence exceeds accuracy by at least 0.05), `smoothing_calibrates` (`best_ece` is at most half of `base_ece`), `temperature_comparable` (`scaled_ece` is within 0.03 of `best_ece`), `smoothing_keeps_accuracy` (`best_accuracy` is at least `base_accuracy - 0.01`: the smoothing that calibrates best costs at most a point of accuracy), `smoothing_evens_wrong_classes` (`teacher`'s `wrong_entropy` is greater than the base's) and `smoothed_teacher_worse_student` (`student_gap` is at least 0.01).

Press **Run analyse.py** and read `results/report.md`. **Not every claim has to hold**: a replication reports what it finds. When one fails, the interesting question is why. Is it this dataset, this network, or the claim itself?
--- starter
"""Turn the claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(data, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    pct = lambda x: f'{100 * x:.1f}%'
    rows = ['| ε | Accuracy | Confidence | ECE | ECE, temperature-scaled | Wrong-class evenness |', '|---|---|---|---|---|---|']
    for t in sorted(data['teachers'], key=lambda t: t['eps']):
        rows.append(f"| {t['eps']:g} | {t['accuracy']:.3f} | {t['confidence']:.3f} | {pct(t['ece'])} | "
                    f"{pct(t['ece_scaled'])} (T = {t['temperature']:g}) | {t['wrong_entropy']:.3f} |")
    s = data['students']
    students = ['', '| Students taught by | Mean test accuracy |', '|---|---|',
                f"| the unsmoothed teacher | {s['unsmoothed_teacher']:.3f} |",
                f"| the teacher smoothed with ε = {data['student_teacher_eps']:g} | {s['smoothed_teacher']:.3f} |",
                f"| the true labels alone | {s['hard_labels']:.3f} |"]
    checks = [
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| Without smoothing the network is overconfident (confidence {pct(v['base_confidence'])}, accuracy {pct(v['base_accuracy'])}) | {yes(v['baseline_overconfident'])} |",
        f"| Label smoothing at least halves the calibration error ({pct(v['base_ece'])} to {pct(v['best_ece'])} at ε = {v['best_eps']:g}) | {yes(v['smoothing_calibrates'])} |",
        f"| Temperature scaling calibrates about as well ({pct(v['scaled_ece'])}) | {yes(v['temperature_comparable'])} |",
        f"| Label smoothing doesn't cost accuracy ({v['best_accuracy']:.3f} at ε = {v['best_eps']:g}, against {v['base_accuracy']:.3f}) | {yes(v['smoothing_keeps_accuracy'])} |",
        f"| Smoothing spreads the teacher's wrong-class probabilities more evenly | {yes(v['smoothing_evens_wrong_classes'])} |",
        f"| A smoothed teacher makes worse students ({100 * v['student_gap']:.1f} points) | {yes(v['smoothed_teacher_worse_student'])} |",
    ]
    teacher = '-'.join(str(n) for n in data['teacher_sizes'])
    student = '-'.join(str(n) for n in data['student_sizes'])
    intro = (f"{teacher} networks trained on {data['n_train']} noisy digits with different amounts of label smoothing ε, "
             f"and {student} students distilled from them at temperature {data['distil_temperature']:g}.")
    return '\n'.join([intro, ''] + rows + students + checks) + '\n'


def main():
    with open('results/results.json') as f:
        data = json.load(f)
    v = verdict(data)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(data, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
--- hint
Start with `teachers = sorted(data['teachers'], key=lambda t: t['eps'])`, then `base, smoothed = teachers[0], teachers[1:]` and `best = min(smoothed, key=lambda t: t['ece'])`.
--- hint
Find the distillation teacher with `next(t for t in teachers if t['eps'] == data['student_teacher_eps'])`. The students' mean accuracies are in `data['students']`, under `unsmoothed_teacher`, `smoothed_teacher` and `hard_labels`.
--- tests
import json
import os

import pytest

from analyse import verdict


def t(eps, acc, conf, e, scaled, wrong):
    return {'eps': eps, 'accuracy': acc, 'confidence': conf, 'ece': e, 'nll': 1.0, 'temperature': 1.0, 'ece_scaled': scaled,
            'wrong_entropy': wrong, 'bins': [], 'bins_scaled': []}


def data(teachers, students):
    return {'teachers': teachers, 'students': students, 'student_teacher_eps': 0.1, 'distil_temperature': 4.0,
            'teacher_sizes': [64, 256, 10], 'student_sizes': [64, 32, 10], 'n_train': 300}


GOOD = [t(0.1, 0.72, 0.62, 0.11, 0.03, 0.99), t(0.0, 0.75, 0.88, 0.13, 0.04, 0.83), t(0.05, 0.745, 0.69, 0.046, 0.046, 0.98), t(0.2, 0.76, 0.52, 0.22, 0.05, 0.996)]


def test_a_result_like_the_paper_passes():
    v = verdict(data(GOOD, {'unsmoothed_teacher': 0.73, 'smoothed_teacher': 0.70, 'hard_labels': 0.735}))
    assert v['base_accuracy'] == 0.75 and v['base_confidence'] == 0.88 and v['base_ece'] == 0.13 and v['scaled_ece'] == 0.04, 'sort by eps first: the unsmoothed teacher is the one with eps 0'
    assert v['best_eps'] == 0.05 and v['best_ece'] == 0.046 and v['best_accuracy'] == 0.745, "best_accuracy is the best-calibrated teacher's accuracy, not the highest"
    assert abs(v['student_gap'] - 0.03) < 1e-12
    for check in ('baseline_overconfident', 'smoothing_calibrates', 'temperature_comparable', 'smoothing_keeps_accuracy',
                  'smoothing_evens_wrong_classes', 'smoothed_teacher_worse_student'):
        assert v[check], check
    json.dumps(v)


def test_the_checks_can_fail():
    bad = [t(0.0, 0.90, 0.91, 0.02, 0.10, 0.9), t(0.05, 0.85, 0.80, 0.05, 0.05, 0.85), t(0.1, 0.84, 0.75, 0.09, 0.02, 0.8)]
    v = verdict(data(bad, {'unsmoothed_teacher': 0.80, 'smoothed_teacher': 0.805, 'hard_labels': 0.8}))
    assert v['best_eps'] == 0.05, 'best is the best-calibrated *smoothed* teacher, even when the unsmoothed one is better'
    for check in ('baseline_overconfident', 'smoothing_calibrates', 'temperature_comparable', 'smoothing_keeps_accuracy',
                  'smoothing_evens_wrong_classes', 'smoothed_teacher_worse_student'):
        assert not v[check], check


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run experiment.py, then press "Run analyse.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        text = f.read()
    assert '| ε |' in text and '| Claim |' in text
