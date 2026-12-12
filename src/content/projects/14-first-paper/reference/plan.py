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
    {
        'name': 'Warmup at a low learning rate',
        'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'where': {'lr': 0.05},
        'predict': '0',
        'why': "Warmup protects the first steps from a learning rate too large for the untrained network, and 0.05 isn't large.",
    },
    {
        'name': 'Warmup at a high learning rate',
        'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'where': {'lr': 0.25},
        'predict': '+',
        'why': 'At a high learning rate the first steps can throw the network into a poor region, and starting small avoids that.',
    },
    {
        'name': 'Decay matters more at a high learning rate',
        'factor': 'schedule', 'from': 'constant', 'to': 'cosine', 'across': ['lr', 0.05, 0.25],
        'predict': '+',
        'why': 'Larger steps leave the final weights noisier, so shrinking them at the end should recover more accuracy.',
    },
]
