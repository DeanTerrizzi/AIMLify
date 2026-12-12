---
id: plan
title: Write the plan first
file: plan.py
kind: code
xp: 50
minutes: 30
---
--- prompt
Now decide what you'll study, **before** running anything. `plan.py` holds your **preregistration**: the question, the design, how you'll judge the results, and what you expect to find, with your reasons. Writing it first is what separates a test from a story told afterwards. With the results in front of you, almost any pattern can be made to look expected. Gelman and Loken (2014) called this the **garden of forking paths**.

**The question.** The default asks whether a small network needs learning-rate warmup, cosine decay or both, at a low and a high learning rate (0.05 and 0.25): 2 × 2 × 2 = 8 configurations. Keep it, or ask your own question by changing `FACTORS`, `FIXED`, `TITLE` and `QUESTION`. Any setting in `DEFAULTS` can be a factor. These questions work well:

- Does weight decay help more when data is scarce? `{'weight_decay': [0.0, 0.01], 'n_train': [100, 1000]}`
- Does label smoothing protect against noisy labels? `{'label_smoothing': [0.0, 0.1], 'label_noise': [0.0, 0.3]}`
- Is a wider or a deeper network better? `{'width': [32, 128], 'depth': [1, 2]}`
- Do batch size and learning rate trade off? `{'batch': [16, 64], 'lr': [0.05, 0.2]}`

Keep it to 16 configurations at most. A run takes about a tenth of a second in the app, so 8 configurations × 40 seeds is about half a minute.

**How you'll judge.** `METRIC` is what you measure, usually `'accuracy'` on the 797 test images. `SESOI` is the smallest effect that would matter, here 1 point of accuracy, or about 8 more test images right. `ALPHA` is the chance of any false claim, shared by all your hypotheses, and `POWER` the chance of detecting a true effect of size `SESOI`. `MAX_SEEDS` is the most seeds per configuration you're willing to run.

**Your hypotheses.** This is the part only you can write. `HYPOTHESES` has one example. Add at least one more, for two to six in all. Each is a dict with:

- `'name'`: a short label for the tables;
- `'factor'`, `'from'` and `'to'`: the change being tested, between two levels of one factor;
- optionally `'where'`: other factors held at one level, such as `{'lr': 0.25}`, for a simple effect;
- optionally `'across'`: `[other, a, b]`, for an interaction, testing whether the effect grows (`'+'`) or shrinks (`'-'`) as `other` goes from `a` to `b`;
- `'predict'`: `'+'` for an increase, `'-'` for a decrease, or `'0'` for no difference that matters (within ±`SESOI`);
- `'why'`: your reason, in at least eight words.

Predict what you really believe, before seeing anything. A prediction that fails isn't a failed project: it's a finding, and often the most interesting one. Each extra hypothesis shares `ALPHA` with the others and makes every interval wider, so test what matters most and leave the rest for the exploratory appendix.

The tests check that the plan is complete and consistent. Only you can make sure the predictions are honest.
--- starter
"""The plan for your study, written before you run it: your preregistration.

Change anything you like now, while no results exist. The first time experiment.py runs, it locks the plan, and if
the plan changes after that, the paper says so: tests chosen after seeing the results aren't really tests.

The settings you can study are the keys of DEFAULTS in lab/train.py: lr, momentum, batch, epochs, warmup, schedule,
width, depth, weight_decay, label_smoothing, n_train, noise and label_noise.
"""

TITLE = 'Warmup or Decay? A Preregistered Study of Learning-Rate Schedules in a Small Network'

QUESTION = ('When a small network is trained with SGD and momentum, does it benefit from learning-rate warmup, from '
            'cosine decay, or from both, and does the answer depend on the learning rate?')

# The settings that vary, each with its levels. Every combination is trained with every seed.
FACTORS = {
    'warmup': [0.0, 0.1],
    'schedule': ['constant', 'cosine'],
    'lr': [0.05, 0.25],
}

# Settings that differ from the defaults but are the same in every run.
FIXED = {}

METRIC = 'accuracy'  # accuracy, loss, train_accuracy or diverged
SESOI = 1.0          # the smallest effect that would matter, in the metric's unit (here, points of accuracy)
ALPHA = 0.05         # the chance of any false claim, shared between all the hypotheses
POWER = 0.8          # the chance of detecting a true effect of size SESOI
MAX_SEEDS = 40       # the most seeds per configuration you're willing to run

HYPOTHESES = [
    {
        'name': 'Decay at a low learning rate',
        'factor': 'schedule', 'from': 'constant', 'to': 'cosine', 'where': {'lr': 0.05},
        'predict': '+',
        'why': 'Shrinking the steps at the end lets SGD settle into a minimum instead of bouncing around it.',
    },
    # TODO: add at least one hypothesis of your own (two to six in all), each with your prediction and why.
]
--- hint
A simple effect looks like `{'name': 'Warmup at a high learning rate', 'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'where': {'lr': 0.25}, 'predict': ..., 'why': ...}`, and an interaction like `{'name': ..., 'factor': 'schedule', 'from': 'constant', 'to': 'cosine', 'across': ['lr', 0.05, 0.25], 'predict': ..., 'why': ...}`. The predictions and reasons are yours to fill in.
--- hint
When a test fails, its message lists everything `check_plan` found wrong, such as a level that isn't in `FACTORS`, or a `'where'` that holds the tested factor itself. Levels must match exactly: `0.1`, not `'0.1'`.
--- tests
import plan
from lab import check_plan, read_plan
from lab.design import MAX_CELLS, MAX_RUNS, cell_count


def test_the_plan_is_complete_and_consistent():
    problems = check_plan(read_plan(plan))
    assert not problems, 'plan.py needs work:\n' + '\n'.join(problems)


def test_there_are_at_least_two_hypotheses():
    assert isinstance(plan.HYPOTHESES, list) and len(plan.HYPOTHESES) >= 2, 'add at least one hypothesis of your own'
    names = [h.get('name') for h in plan.HYPOTHESES]
    assert len(set(names)) == len(names), 'give each hypothesis its own name'


def test_every_prediction_has_a_reason():
    for h in plan.HYPOTHESES:
        assert h.get('predict') in ('+', '-', '0'), f"{h.get('name')}: predict '+', '-' or '0'"
        assert len(str(h.get('why', '')).split()) >= 8, f"{h.get('name')}: give your reason in at least eight words"


def test_the_study_is_affordable():
    cells = cell_count(plan.FACTORS)
    assert cells <= MAX_CELLS, f'{cells} configurations: keep it to {MAX_CELLS}'
    assert cells * plan.MAX_SEEDS <= MAX_RUNS, f'{cells * plan.MAX_SEEDS} runs: keep it to {MAX_RUNS}'
