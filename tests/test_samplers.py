"""Basic properties of the CCS sampler."""

import numpy as np

from ccs_mccfr import CCSSampler, make_sampler


def test_marginal_is_correct():
    """Over random phases, the first draw follows the chance distribution."""
    probs = [0.5, 0.3, 0.2]
    np.random.seed(0)
    counts = np.zeros(3)
    for _ in range(20000):
        counts[CCSSampler().sample_index("c", probs)] += 1
    assert np.allclose(counts / counts.sum(), probs, atol=0.01)


def test_frequencies_are_balanced():
    """Along one persistent sequence, counts stay within O(log N) of N/m."""
    np.random.seed(1)
    s = make_sampler("ccs")
    counts = np.zeros(3)
    for _ in range(3000):
        counts[s.sample_index("c", [1 / 3] * 3)] += 1
    assert np.abs(counts - 1000).max() <= 5


def test_nodes_are_independent_streams():
    """Each chance node keeps its own sequence."""
    np.random.seed(2)
    s = make_sampler("ccs")
    s.sample_index("a", [0.5, 0.5])
    s.sample_index("b", [0.5, 0.5])
    assert set(s._point) == {"a", "b"}
