"""One CFD evaluation per posterior update, with the original eight observations.

python notebooks/cylinder_sequential.py --run /tmp/new-sequential-study
python notebooks/cylinder_sequential.py
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from bayesian_optimization_code import optimize, replay

HERE = Path(__file__).resolve().parent


def sequential(root, rows, budget=20):
    """Each call adds exactly one new setting before the next GP update."""
    return optimize(root, references=rows, budget=budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="New directory for 12 sequential simulations")
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = np.loadtxt(HERE/"cylinder_sequential.csv", delimiter=",")
    if args.run:
        args.run.mkdir(parents=True)
        results = sequential(args.run, saved[:8])
    else:
        results = saved
    if results.shape != (20, 8):
        raise ValueError("Expected 20 evaluations")
    replay(results, fit=bool(args.run))
