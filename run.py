"""Run External Sampling MCCFR with i.i.d. or CCS chance sampling.

Example:
    python run.py --game leduc_poker --sampler ccs --touches 1500000 --seed 0
"""

import argparse

import numpy as np
import pyspiel
from open_spiel.python.algorithms.exploitability import exploitability

from ccs_mccfr import CCSExternalSamplingSolver, make_sampler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="leduc_poker")
    ap.add_argument("--sampler", choices=["iid", "ccs"], default="ccs")
    ap.add_argument("--touches", type=int, default=1_500_000,
                    help="node-touch budget")
    ap.add_argument("--checkpoints", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    game = pyspiel.load_game(args.game)
    np.random.seed(args.seed)
    solver = CCSExternalSamplingSolver(game, make_sampler(args.sampler))
    marks = [args.touches * (i + 1) // args.checkpoints
             for i in range(args.checkpoints)]
    for mark in marks:
        while solver.node_touches < mark:
            solver.iteration()
        expl = exploitability(game, solver.average_policy())
        print(f"touches={solver.node_touches:>10d}  exploitability={expl:.6f}")


if __name__ == "__main__":
    main()
