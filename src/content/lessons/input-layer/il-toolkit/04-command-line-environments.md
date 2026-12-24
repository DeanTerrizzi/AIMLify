---
id: command-line-environments
title: The Command Line and Python Environments
summary: Work like an engineer. The shell commands you'll use every day, pipes and redirection, running scripts with arguments, remote GPU machines, and reproducible Python environments with venv, pip and lockfiles.
minutes: 20
xp: 75
tags: toolkit, shell, command line, environments, reproducibility
added: 0.5.0
---

Notebooks are great for exploring. Real projects run as scripts, on remote machines, launched from a **terminal**. If you've only clicked around graphical tools, the command line can feel hostile at first. It's actually a small language, and about twenty commands cover nearly everything you'll do.

## Finding your way around

The shell always has a **current directory**. These commands move around and look at things:

| Command | What it does |
|---|---|
| `pwd` | print the current directory |
| `ls -la` | list files, including hidden ones, with sizes |
| `cd data/raw` | change directory (`cd ..` goes up, `cd ~` goes home) |
| `mkdir -p runs/exp1` | make a directory, including missing parents |
| `cp a b`, `mv a b` | copy, and move or rename |
| `rm file` | delete. There is no recycle bin, so be careful with `rm -r` |
| `cat`, `head -n 5`, `tail -f log.txt` | show a file, its first lines, or follow a growing log |
| `less big.csv` | page through a big file (press `q` to quit) |
| `grep "loss" train.log` | lines containing a pattern |
| `wc -l data.csv` | count lines |

## Pipes and redirection

Small commands combine into powerful ones. A **pipe** `|` sends one command's output into the next:

```bash
grep "val_loss" train.log | tail -n 3           # the last three validation losses
cut -d, -f3 users.csv | sort | uniq -c | sort -rn | head   # most common values in column 3
```

**Redirection** sends output to a file: `>` overwrites and `>>` appends.

```bash
python evaluate.py > results.txt 2> errors.txt   # 2> captures error messages separately
```

## Running scripts with arguments

Scripts take settings as **command-line arguments**, so the same code can run many experiments:

```bash
python train.py --lr 3e-4 --epochs 20 --model resnet18
```

Inside, Python's standard `argparse` module turns those strings into typed values, with defaults and a free `--help` message. You'll write a parser in the exercise.

**Environment variables** are settings the shell passes to every program: `export CUDA_VISIBLE_DEVICES=0` chooses a GPU, and `PATH` lists where the shell looks for programs. API keys often live in environment variables, which keeps them out of your code (but never print them in logs).

## Working on remote machines

GPUs usually live on a server or in the cloud. You'll connect with `ssh user@host`, copy files with `scp` or `rsync -avz`, and keep long jobs alive after you disconnect with `tmux` (or `nohup python train.py &`). Get into the habit of logging to files and saving checkpoints: remote jobs die for boring reasons, such as a network blip or a preempted machine.

## Python environments

Different projects need different library versions. Install everything globally and sooner or later two projects will need incompatible versions of the same library. The fix is an **environment** per project:

```bash
python -m venv .venv              # create an isolated environment in .venv/
source .venv/bin/activate         # use it (Windows: .venv\Scripts\activate)
pip install numpy pandas scikit-learn
pip freeze > requirements.txt     # record exact versions
```

Activating an environment simply puts its `bin/` directory first on your `PATH`, so `python` and `pip` mean *this project's* copies.

For reproducibility, record exact versions. `requirements.txt` with pinned versions (`numpy==2.3.1`) is the minimum. Modern tools such as **uv** and **Poetry** write a **lockfile** that pins every transitive dependency too, and uv also installs packages much faster than pip. **Conda** (or the faster mamba) also manages non-Python pieces such as CUDA libraries, which is why many deep-learning setups use it.

:::callout tip A reproducible project in one glance
A repository someone else can run has: a lockfile or pinned requirements, a README with the exact commands, a fixed random seed, configuration in files or arguments rather than edited code, and a note of the hardware it was run on. Your future self is that "someone else".
:::

:::exercise
id: toolkit-argparse
title: A training script's argument parser
--- prompt
Write `build_parser()` returning an `argparse.ArgumentParser` that understands:

- `--lr`: a float, default `1e-3`;
- `--epochs`: an int, default `10`;
- `--model`: one of `"linear"`, `"mlp"` or `"cnn"`, default `"mlp"` (use `choices=`);
- `--dry-run`: a flag that is `False` unless given (use `action="store_true"`).

argparse turns `--dry-run` into the attribute `dry_run`.
--- starter
import argparse

def build_parser():
    parser = argparse.ArgumentParser(description="Train a model")
    return parser
--- solution
import argparse

def build_parser():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="number of passes over the data")
    parser.add_argument("--model", choices=["linear", "mlp", "cnn"], default="mlp")
    parser.add_argument("--dry-run", action="store_true", help="set everything up but don't train")
    return parser
--- tests
p = build_parser()
a = p.parse_args([])
assert all(hasattr(a, k) for k in ("lr", "epochs", "model", "dry_run")), "Add all four arguments: --lr, --epochs, --model and --dry-run"
assert (a.lr, a.epochs, a.model, a.dry_run) == (1e-3, 10, "mlp", False), "Defaults: lr 1e-3, 10 epochs, mlp, no dry run"
a = p.parse_args(["--lr", "3e-4", "--epochs", "20", "--model", "cnn", "--dry-run"])
assert a.lr == 3e-4 and isinstance(a.lr, float), "--lr should be converted to a float"
assert a.epochs == 20 and isinstance(a.epochs, int), "--epochs should be converted to an int"
assert a.model == "cnn" and a.dry_run is True, "Read --model and the --dry-run flag"
import contextlib, io
try:
    with contextlib.redirect_stderr(io.StringIO()):
        p.parse_args(["--model", "transformer"])
    rejected = False
except SystemExit:
    rejected = True
assert rejected, "Unknown model names should be rejected (use choices=)"
--- hint
`parser.add_argument("--lr", type=float, default=1e-3)`, and similarly for the others. For the flag: `parser.add_argument("--dry-run", action="store_true")`.
:::

:::quiz
Q: What does the | (pipe) do in grep "loss" log.txt | tail -n 3?
+ Sends grep's output into tail as its input
- Runs both commands at the same time on log.txt
- Saves grep's output to a file called tail
- Means "or"
E: Pipes chain small tools into one pipeline.

Q: What is the difference between > and >> ?
+ > overwrites the file, >> appends to it
- > appends, >> overwrites
- They are the same
- >> redirects error messages
E: Use >> to add to a log without destroying what's already there.

Q: What does activating a virtual environment actually change?
+ It puts the environment's folder first on your PATH
- It installs Python again
- It copies all your global packages, so that you can change them safely
- It starts a virtual machine
E: The commands python and pip then mean the environment's own. Activation is mostly a PATH change; deactivate undoes it.

Q: Why pin exact package versions (or use a lockfile)?
+ So that later installs give the same versions
- Pinned versions run faster, because pip compiles them
- pip refuses to install packages that aren't pinned
- To use less disk space
E: Unpinned installs can silently pick up new versions that change behaviour.
:::
