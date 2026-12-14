"""Chance-node samplers for MCCFR.

Every sampler returns one outcome index for a chance node identified by
``key`` (the full history string, i.e. a concrete chance node). The marginal
law of each returned index equals ``probs``; samplers differ only in how
successive visits to the same node are correlated.
"""

from typing import Dict, Sequence

import numpy as np

GOLDEN_STEP = (5 ** 0.5 - 1) / 2  # g = (sqrt(5) - 1) / 2


def quantile_map(u: float, probs: Sequence[float]) -> int:
    """Return the outcome k whose CDF interval [F_{k-1}, F_k) contains u."""
    cdf = np.cumsum(np.asarray(probs, dtype=np.float64))
    cdf[-1] = 1.0  # guard against floating-point shortfall
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(probs) - 1)


class ChanceSampler:
    """Interface: ``sample_index(key, probs) -> int``."""

    name = "base"

    def reset(self) -> None:
        """Forget all per-node state."""

    def sample_index(self, key: str, probs: Sequence[float]) -> int:
        raise NotImplementedError


class IIDSampler(ChanceSampler):
    """Standard MCCFR: an independent draw on every visit."""

    name = "iid"

    def sample_index(self, key: str, probs: Sequence[float]) -> int:
        return int(np.random.choice(len(probs), p=np.asarray(probs)))


class CCSSampler(ChanceSampler):
    """Correlated Chance Sampling (CCS).

    Each concrete chance node c keeps a persistent randomly shifted Weyl
    sequence u_n = (phi_c + n * g) mod 1 with phi_c ~ U[0, 1). Visit n uses
    u_n and maps it to an outcome through the quantile map.
    """

    name = "ccs"

    def __init__(self, step: float = GOLDEN_STEP) -> None:
        self.step = float(step)
        self._point: Dict[str, float] = {}

    def reset(self) -> None:
        self._point = {}

    def sample_index(self, key: str, probs: Sequence[float]) -> int:
        if key not in self._point:
            self._point[key] = float(np.random.random())  # random phase phi_c
        u = self._point[key]
        self._point[key] = (u + self.step) % 1.0  # advance the sequence
        return quantile_map(u, probs)


SAMPLERS = {"iid": IIDSampler, "ccs": CCSSampler}


def make_sampler(name: str) -> ChanceSampler:
    """Build a sampler by name ('iid' or 'ccs')."""
    if name not in SAMPLERS:
        raise ValueError(f"unknown sampler '{name}', choices: {list(SAMPLERS)}")
    return SAMPLERS[name]()


__all__ = ["ChanceSampler", "IIDSampler", "CCSSampler", "GOLDEN_STEP",
           "quantile_map", "make_sampler"]
