"""Writing it up: the tables, sentences and figure that the paper (README.md) is built from."""
import itertools

import numpy as np

from .claims import number, percent, signed
from .design import UNITS, cell_count, level, short
from .effects import contrast
from .stats import mean_ci
from .train import DEFAULTS

PREDICTED = {'+': 'increase', '-': 'decrease', '0': 'no difference that matters'}
INK, SECONDARY, GRID, BASELINE, SERIES = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#257de0'


_n, _s = number, signed


def _unit(plan):
    scale, unit, digits, what = UNITS[plan['metric']]
    return scale, (f' {unit}' if unit else ''), digits, what


def _and(items):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def _absolute(plan):
    """The unit of the metric's own values: accuracies are shown as percentages."""
    return ' (%)' if UNITS[plan['metric']][0] == 100 else ''


def factor_text(factors):
    return ' · '.join(f"{k}: {', '.join(level(v) for v in levels)}" for k, levels in factors.items())


def pilot_md(pilot, plan):
    """The pilot's table and what it decided."""
    scale, u, digits, what = _unit(plan)
    seeds, n, m = pilot['seeds'], pilot['n'], len(pilot['hypotheses'])
    lines = [
        f"The pilot trained every configuration with {len(seeds)} seeds ({seeds[0]} to {seeds[-1]}), which the study "
        f"never reuses. For each hypothesis, the spread of its effect from seed to seed gives the number of seeds "
        f"needed to detect a true effect of {_n(plan['sesoi'], digits)}{u} with {100 * plan['power']:g}% power, with "
        f"α = {plan['alpha']:g} shared between the {m} hypotheses (Bonferroni).",
        '',
        f'| | Hypothesis | Spread over seeds (sd) | Seeds needed | Smallest effect {n} seeds can detect |',
        '|---|---|---|---|---|',
    ]
    for i, h in enumerate(pilot['hypotheses']):
        lines.append(f"| H{i + 1} | {h['name']} | {_n(h['sd'], digits + 1)}{u} | {h['needed']} | "
                     f"{_n(h['detectable'], digits)}{u} |")
    runs = pilot['configurations'] * n
    lines += ['', f"**The study uses {n} seeds**: {pilot['configurations']} configurations × {n} seeds = {runs:,} runs."]
    if pilot['capped']:
        few = [f'H{i + 1}' for i, h in enumerate(pilot['hypotheses']) if h['needed'] > n]
        which = ', '.join(few[:-1]) + ' and ' + few[-1] if len(few) > 1 else few[0]
        lines.append(f"That's the most the plan allows (MAX_SEEDS). With {n} seeds, {which} can only reliably detect "
                     f"the effects in the last column, so a real effect smaller than that may come out as unclear.")
    elif max(h['needed'] for h in pilot['hypotheses']) < n:
        lines.append(f'That\'s the minimum of {n} seeds: a spread estimated from fewer seeds is too rough to trust.')
    return '\n'.join(lines) + '\n'


def settings_table(plan):
    rows = ['| Setting | Value |', '|---|---|']
    for k, v in DEFAULTS.items():
        if k in plan['factors']:
            value = 'varied: ' + ', '.join(level(x) for x in plan['factors'][k])
        else:
            value = level(plan['fixed'].get(k, v))
        rows.append(f'| {k} | {value} |')
    return '\n'.join(rows)


def method_md(plan, n, lock, changed, current_hash, diverged=0):
    """The method section: data, model, design and analysis, with every setting in a table."""
    scale, u, digits, what = _unit(plan)
    c = {**DEFAULTS, **plan['fixed']}
    m, cells = len(plan['hypotheses']), cell_count(plan['factors'])
    level_text = percent(1 - plan['alpha'] / m)
    varied = lambda k: k in plan['factors']
    train_text = 'up to 1,000' if varied('n_train') else f"{c['n_train']:,}"
    noise_text = 'noise (varied, see Table 1)' if varied('noise') else f"noise of standard deviation {level(c['noise'])}"
    text = [
        f"**Data.** scikit-learn's 1,797 handwritten digits (8 × 8 pixels), with Gaussian {noise_text} added to every "
        f"pixel. For each seed, 797 images are held out for testing and {train_text} of the others are used for training.",
        '',
        f"**Model and training.** A fully connected ReLU network with He-initialised weights, trained by minibatch "
        f"SGD with momentum on the cross-entropy loss, with the settings in Table 1. A run whose loss stops being "
        f"finite is stopped and scored as a guess (10% accuracy); "
        + (f"{diverged} of the {cells * n:,} runs did." if diverged else "none of the runs did."),
        '',
        f"**Design.** A full factorial design over {_and(f'{k} ({len(v)} levels)' for k, v in plan['factors'].items())} "
        f"gives {cells} configurations, and each was "
        f"trained with seeds 0 to {n - 1}: {cells * n:,} runs. A seed fixes the data split, the pixel noise, the "
        f"initial weights and the order of the minibatches, so for a given seed every configuration sees the same "
        f"draws, and every comparison is paired by seed.",
        '',
        f"**Analysis.** Before the study ran, the plan (Appendix A) fixed the question, the {m} hypotheses, the metric "
        f"({what}) and the smallest effect that would matter: {_n(plan['sesoi'], digits)}{u}. Each hypothesis's effect "
        f"was computed seed by seed and summarised by its mean and a t interval at the {level_text} level. By the "
        f"Bonferroni inequality, all {m} intervals then hold together with probability at least "
        f"{100 * (1 - plan['alpha']):g}%. An interval entirely above or below zero is reported as an increase or a "
        f"decrease; one strictly inside ±{_n(plan['sesoi'], digits)}{u} as no difference that matters; anything else "
        f"as unclear. The number of seeds came from a pilot study with separate seeds (Appendix B).",
        '',
        f"**Table 1.** The training settings.",
        '',
        settings_table(plan),
        '',
        f"The plan was locked on {lock['date']} (hash `{lock['hash']}`), when the study first ran.",
    ]
    if changed:
        text[-1] += (f" **It has changed since** (hash `{current_hash}`), so these tests weren't all fixed before "
                     f"the results were seen: treat them as exploratory.")
    return '\n'.join(text) + '\n'


def findings_md(results, plan, seeds, table):
    """The preregistered tests (Table 2), one sentence per hypothesis, and every configuration (Table 3)."""
    scale, u, digits, what = _unit(plan)
    n, m = len(seeds), len(results)
    supported = sum(r['supported'] for r in results)
    lines = [
        f"**Table 2.** The preregistered tests. Effects are means over {n} seeds, in {UNITS[plan['metric']][1] or 'units of ' + what}, "
        f"with {percent(results[0]['level'])} intervals.",
        '',
        '| | Hypothesis | Predicted | Effect | Interval | Verdict | Prediction | Positive in |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for i, r in enumerate(results):
        lines.append(f"| H{i + 1} | {r['name']} | {PREDICTED[r['predict']]} | {_s(r['estimate'], digits)} | "
                     f"{_s(r['low'], digits)} to {_s(r['high'], digits)} | {r['verdict']} | "
                     f"{'supported' if r['supported'] else '**not supported**'} | {100 * r['wins']:.0f}% of seeds |")
    lines += ['', f'{supported} of {m} predictions were supported.', '']
    lines += [f"- **H{i + 1} {r['name']}.** {r['sentence']}" for i, r in enumerate(results)]
    names = list(plan['factors'])
    head = ' | '.join(names)
    lines += ['', f"**Table 3.** Every configuration: mean {what}{_absolute(plan)} over {n} seeds, with a 95% interval.",
              '', f'| {head} | Mean | 95% interval |', '|' + '---|' * (len(names) + 2)]
    for cell, values in table.items():
        mean, low, high = mean_ci(np.asarray(values) * scale)
        lines.append(f"| {' | '.join(level(v) for v in cell)} | {_n(mean, digits)} | {_n(low, digits)} to {_n(high, digits)} |")
    return '\n'.join(lines) + '\n'


def explore(table, factors, scale):
    """Every main effect (first level to each other level) and two-way interaction, with unadjusted 95% intervals."""
    rows = []
    names = list(factors)
    for f in names:
        first = factors[f][0]
        for lv in factors[f][1:]:
            d = contrast(table, factors, f, first, lv) * scale
            rows.append((f'{f}: {level(first)} → {level(lv)}', *mean_ci(d)))
    for f, g in itertools.combinations(names, 2):
        f0, g0 = factors[f][0], factors[g][0]
        for lf, lg in itertools.product(factors[f][1:], factors[g][1:]):
            d = (contrast(table, factors, f, f0, lf, {g: lg}) - contrast(table, factors, f, f0, lf, {g: g0})) * scale
            rows.append((f'{f}: {level(f0)} → {level(lf)}, as {g} goes {level(g0)} → {level(lg)}', *mean_ci(d)))
    return rows


def exploratory_md(rows, plan):
    scale, u, digits, what = _unit(plan)
    lines = [
        f"Every main effect and two-way interaction, including the ones the plan named, each with an unadjusted 95% "
        f"interval. With {len(rows)} comparisons, one or two can look convincing by chance alone, so treat these as "
        f"leads for the next study rather than findings. An interaction is how much the first effect changes as the "
        f"second factor changes.",
        '',
        f"| Effect on {what} | Change | 95% interval |",
        '|---|---|---|',
    ]
    lines += [f'| {name} | {_s(mean, digits)}{u} | {_s(low, digits)} to {_s(high, digits)} |' for name, mean, low, high in rows]
    return '\n'.join(lines) + '\n'


def plan_md(locked, lock, changed):
    """The plan as it was locked: Appendix A."""
    scale, u, digits, what = _unit(locked)
    m = len(locked['hypotheses'])
    fixed = ', '.join(f'{k} = {level(v)}' for k, v in locked['fixed'].items()) or 'nothing (every other setting at its default)'
    lines = [
        f"Written before the study ran, and locked on {lock['date']} (hash `{lock['hash']}`)."
        + (' **The plan has changed since; this is the version that was locked.**' if changed else ''),
        '',
        f"**Question.** {locked['question']}",
        '',
        f"**Factors.** {factor_text(locked['factors'])}. **Fixed:** {fixed}.",
        '',
        f"**Metric:** {what}. **Smallest effect that matters:** ±{_n(locked['sesoi'], digits)}{u}. **α:** "
        f"{locked['alpha']:g}, shared by {m} hypotheses (Bonferroni). **Power:** {100 * locked['power']:g}%, at most "
        f"{locked['max_seeds']} seeds.",
        '',
        '| | Hypothesis | Comparison | Prediction | Why |',
        '|---|---|---|---|---|',
    ]
    for i, h in enumerate(locked['hypotheses']):
        lines.append(f"| H{i + 1} | {h['name']} | {short(h)} | {PREDICTED[h['predict']]} | {h['why']} |")
    return '\n'.join(lines) + '\n'


def figure(results, seeds, table, plan, path):
    """Two panels: the preregistered tests as a forest plot, and every configuration's mean."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scale, u, digits, what = _unit(plan)
    names = list(plan['factors'])
    cells = list(table)
    rows = max(len(results), 0.6 * len(cells))
    fig, (tests, configs) = plt.subplots(1, 2, figsize=(11, 1.8 + 0.55 * rows))
    for ax in (tests, configs):
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(BASELINE)
        ax.tick_params(colors=SECONDARY, labelcolor=INK, length=0)
        ax.grid(axis='x', color=GRID, linewidth=1)
        ax.set_axisbelow(True)

    def dots(ax, values, labels):
        ys = np.arange(len(values))[::-1]
        for y, (mean, low, high) in zip(ys, values):
            ax.plot([low, high], [y, y], color=SERIES, linewidth=2, solid_capstyle='round')
            ax.plot(mean, y, 'o', color=SERIES, markersize=8, markeredgecolor='white', markeredgewidth=2)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_ylim(-0.7, len(values) - 0.05)

    sesoi = plan['sesoi']
    tests.axvspan(-sesoi, sesoi, color=SECONDARY, alpha=0.1, linewidth=0)
    tests.vlines(0, -0.7, len(results) - 0.6, color=SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    dots(tests, [(r['estimate'], r['low'], r['high']) for r in results],
         [f"H{i + 1} {r['name']}\n{r['verdict']}, {'as predicted' if r['supported'] else 'not as predicted'}"
          for i, r in enumerate(results)])
    tests.text(0, len(results) - 0.3, f'±{_n(sesoi, digits)}{u}: too small to matter', color=SECONDARY, fontsize=8,
               ha='center', va='center')
    tests.set_xlabel(f"effect on {what}" + (f' ({u.strip()})' if u else ''), color=SECONDARY)
    tests.set_title(f'Preregistered tests, {percent(results[0]["level"])} intervals', color=INK, fontsize=11, loc='left')

    dots(configs, [mean_ci(np.asarray(table[c]) * scale) for c in cells],
         [', '.join(f'{k} {level(v)}' for k, v in zip(names, c)) for c in cells])
    configs.set_xlabel(f'{what}{_absolute(plan)}, mean of {len(seeds)} seeds', color=SECONDARY)
    configs.set_title('Each configuration, 95% intervals', color=INK, fontsize=11, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor='white')
    plt.close(fig)
