"""
Tests for learning/temperature_sweep.py.
"""

import numpy as np
import pytest
from learning.temperature_sweep import (
    compute_policy_entropy,
    FIXED_REFERENCE_STATES,
    ALPHAS,
)


def test_entropy_uniform_q_gives_max_entropy_regardless_of_alpha():
    """
    Closed-form case: if Q(s,.) is constant across actions, softmax(Q/alpha)
    is uniform for ANY alpha > 0, so entropy = log(n_actions) exactly,
    independent of alpha. Hand-calculable: for 7 actions, log(7) = 1.945910...
    """
    n_actions = 7
    Q = np.zeros((1, n_actions))
    Q[0, :] = 5.0  # any constant value -- softmax is invariant to a constant shift too
    expected = np.log(n_actions)

    for alpha in (0.1, 0.5, 1.0, 2.0):
        h = compute_policy_entropy(Q, 0, alpha)
        assert h == pytest.approx(expected, abs=1e-10), (
            f"alpha={alpha}: expected log(7)={expected}, got {h}"
        )


def test_entropy_two_action_closed_form():
    """
    Closed-form case with a non-uniform policy: Q = [0, ln(2)], alpha=1.
    softmax gives probs = [exp(0), exp(ln2)] / (exp(0)+exp(ln2)) = [1, 2] / 3
    = [1/3, 2/3].
    H = -(1/3 * ln(1/3) + 2/3 * ln(2/3)) = ln(3) - (2/3)*ln(2)
      = 1.098612... - 0.462098... = 0.636514...
    (derived by hand, then independently cross-checked with the closed-form
    algebra above -- not just recomputed via the function under test).
    """
    Q = np.array([[0.0, np.log(2.0)]])
    alpha = 1.0
    expected = np.log(3.0) - (2.0 / 3.0) * np.log(2.0)

    h = compute_policy_entropy(Q, 0, alpha)
    assert h == pytest.approx(expected, abs=1e-10)
    assert h == pytest.approx(0.636514, abs=1e-5)


def test_entropy_is_bounded_between_zero_and_log_n_actions():
    """Shannon entropy of a categorical distribution over n actions is always in [0, log(n)]."""
    rng = np.random.default_rng(0)
    n_actions = 7
    Q = rng.normal(0, 5, size=(20, n_actions))
    for s in range(20):
        for alpha in (0.1, 0.5, 1.0, 2.0):
            h = compute_policy_entropy(Q, s, alpha)
            assert -1e-9 <= h <= np.log(n_actions) + 1e-9


def test_entropy_decreases_as_alpha_shrinks_for_fixed_nonuniform_q():
    """
    For a FIXED, non-constant Q-row, entropy of softmax(Q/alpha) must
    increase monotonically as alpha increases (this is the textbook
    single-Q-table intuition -- distinct from the sweep's actual result,
    where each alpha trains its OWN Q-table; see writeup.md's Part E
    discussion of the Q_spread/alpha ratio mechanism for why the full
    sweep's result differs from this single-Q-table case).
    """
    Q = np.array([[0.0, 1.0, 2.0, -1.0, 0.5, 3.0, -2.0]])
    entropies = [compute_policy_entropy(Q, 0, alpha) for alpha in (0.1, 0.5, 1.0, 5.0, 50.0)]
    assert all(e2 >= e1 - 1e-9 for e1, e2 in zip(entropies, entropies[1:]))


def test_fixed_reference_states_are_valid_and_reused_from_part_b():
    """FIXED_REFERENCE_STATES must be exactly the 10 states from Part B's
    boltzmann_verification output, and valid indices into the 576-state table."""
    assert len(FIXED_REFERENCE_STATES) == 10
    assert len(set(FIXED_REFERENCE_STATES)) == 10  # no duplicates
    for s in FIXED_REFERENCE_STATES:
        assert 0 <= s < 576
    assert FIXED_REFERENCE_STATES == [275, 299, 251, 323, 324, 300, 276, 226, 252, 225]


def test_alphas_sweep_values():
    assert ALPHAS == [0.1, 0.3, 0.5, 1.0, 2.0]
