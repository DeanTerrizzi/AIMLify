"""Turn the claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    teachers = sorted(data['teachers'], key=lambda t: t['eps'])
    base, smoothed = teachers[0], teachers[1:]
    best = min(smoothed, key=lambda t: t['ece'])
    teacher = next(t for t in teachers if t['eps'] == data['student_teacher_eps'])
    s = data['students']
    gap = s['unsmoothed_teacher'] - s['smoothed_teacher']
    return {
        'base_accuracy': base['accuracy'],
        'base_confidence': base['confidence'],
        'base_ece': base['ece'],
        'scaled_ece': base['ece_scaled'],
        'best_eps': best['eps'],
        'best_ece': best['ece'],
        'best_accuracy': best['accuracy'],
        'student_gap': gap,
        'baseline_overconfident': base['confidence'] - base['accuracy'] >= 0.05,
        'smoothing_calibrates': best['ece'] <= base['ece'] / 2,
        'temperature_comparable': abs(base['ece_scaled'] - best['ece']) <= 0.03,
        'smoothing_keeps_accuracy': best['accuracy'] >= base['accuracy'] - 0.01,
        'smoothing_evens_wrong_classes': teacher['wrong_entropy'] > base['wrong_entropy'],
        'smoothed_teacher_worse_student': gap >= 0.01,
    }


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
