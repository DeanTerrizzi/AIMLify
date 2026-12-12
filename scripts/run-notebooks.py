#!/usr/bin/env python3
"""Run every code cell of the given notebooks in order, like Colab's "Run all".

CI runs this with AIML_QUICK=1 on a CPU so the Colab notebooks in notebooks/ keep working:
quick mode shrinks models and step counts and skips downloads. The project notebooks also read
AIML_TINY_GPT_DIR, AIML_ASK_DOCS_DIR and AIML_FLASH_DIR: a learner's exported repo to use instead of a GitHub URL. Needs torch, numpy,
scikit-learn and matplotlib. Usage: AIML_QUICK=1 python scripts/run-notebooks.py notebooks/*.ipynb
"""
import json
import os
import sys
import tempfile
import time
import traceback

import matplotlib

matplotlib.use("Agg")  # no windows: plots are drawn and discarded

import warnings

warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")


def run(path: str) -> bool:
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    name = os.path.basename(path)
    namespace = {"__name__": "__main__"}
    start = time.perf_counter()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        # Shell (!) and magic (%) lines only work inside Jupyter.
        lines = [line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))]
        try:
            exec(compile("\n".join(lines), f"{name} [cell {i}]", "exec"), namespace)
        except Exception:
            traceback.print_exc()
            print(f"FAIL  {name}: cell {i} raised an error")
            return False
    print(f"PASS  {name} ({time.perf_counter() - start:.1f}s)")
    return True


def main() -> int:
    paths = [os.path.abspath(p) for p in sys.argv[1:]]
    # Notebooks that need files from this repo (lessons, project data) read them from here instead of
    # downloading them, so tests run offline and against the current checkout.
    os.environ.setdefault("AIML_REPO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if not paths:
        print(__doc__)
        return 2
    ok = True
    for path in paths:
        # Each notebook runs in its own scratch directory so saved files don't land in the repo.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                ok = run(path) and ok
            finally:
                os.chdir(cwd)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
