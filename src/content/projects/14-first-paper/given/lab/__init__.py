"""A small toolkit for doing a study properly: reproducible runs, paired statistics, a plan written in advance, and
claims that say no more than the evidence."""
from .data import load
from .train import DEFAULTS, METRICS, SCHEDULES, VERSION, lr_at, train
from .config import canonical, config_hash, full, grid, plain
from .runner import load_cache, run_all
from .stats import detectable, mean_ci, seeds_needed, win_rate
from .effects import cells, contrast, effect
from .claims import number, percent, sentence, signed, supports, verdict
from .design import UNITS, check_plan, describe, plan_hash, read_plan
