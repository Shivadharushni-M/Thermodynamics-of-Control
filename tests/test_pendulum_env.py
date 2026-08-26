"""
Tests for learning/pendulum_env.py discretization logic.
"""

import numpy as np
import pytest
from learning.pendulum_env import (
    discretize_obs,
    action_index_to_torque,
    ACTION_VALUES,
    THETA_EDGES,
    THETA_DOT_EDGES,
    N_THETA_BINS,
    N_THETA_DOT_BINS,
    N_STATES,
    N_ACTION_BINS,
    THETA_DOT_RANGE,
)


def test_discretization_is_deterministic():
    """Same continuous observation must always map to the same discrete state."""
    obs = (np.cos(0.7), np.sin(0.7), 2.5)
    s1 = discretize_obs(obs)
    s2 = discretize_obs(obs)
    s3 = discretize_obs(obs)
    assert s1 == s2 == s3


def test_state_index_in_valid_range():
    """Discretized state index must always be a valid index into the 576-state table."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        theta = rng.uniform(-np.pi, np.pi)
        theta_dot = rng.uniform(-THETA_DOT_RANGE, THETA_DOT_RANGE)
        obs = (np.cos(theta), np.sin(theta), theta_dot)
        s = discretize_obs(obs)
        assert 0 <= s < N_STATES


def test_bin_edges_cover_full_range_no_gaps():
    """Bin edges must be contiguous (no gaps) and span the full declared range."""
    assert THETA_EDGES[0] == pytest.approx(-np.pi)
    assert THETA_EDGES[-1] == pytest.approx(np.pi)
    assert len(THETA_EDGES) == N_THETA_BINS + 1
    assert np.all(np.diff(THETA_EDGES) > 0), "theta bin edges must be strictly increasing"

    assert THETA_DOT_EDGES[0] == pytest.approx(-THETA_DOT_RANGE)
    assert THETA_DOT_EDGES[-1] == pytest.approx(THETA_DOT_RANGE)
    assert len(THETA_DOT_EDGES) == N_THETA_DOT_BINS + 1
    assert np.all(np.diff(THETA_DOT_EDGES) > 0), "theta_dot bin edges must be strictly increasing"


def test_every_bin_reachable():
    """Every (theta_bin, theta_dot_bin) combination should be reachable by some observation
    (i.e. discretize_obs is not silently collapsing bins)."""
    reached = set()
    rng = np.random.default_rng(1)
    # Sample densely across the grid using bin centers directly.
    for i in range(N_THETA_BINS):
        theta_center = (THETA_EDGES[i] + THETA_EDGES[i + 1]) / 2
        for j in range(N_THETA_DOT_BINS):
            theta_dot_center = (THETA_DOT_EDGES[j] + THETA_DOT_EDGES[j + 1]) / 2
            obs = (np.cos(theta_center), np.sin(theta_center), theta_dot_center)
            s = discretize_obs(obs)
            reached.add(s)
    assert len(reached) == N_STATES, (
        f"Expected all {N_STATES} states reachable via bin centers, got {len(reached)}"
    )


def test_boundary_values_do_not_crash_and_are_in_range():
    """Exact boundary values (+-pi, +-8) must map to a valid in-range bin, not raise/overflow."""
    boundary_obs = [
        (np.cos(-np.pi), np.sin(-np.pi), -THETA_DOT_RANGE),
        (np.cos(np.pi), np.sin(np.pi), THETA_DOT_RANGE),
        (np.cos(0.0), np.sin(0.0), 0.0),
    ]
    for obs in boundary_obs:
        s = discretize_obs(obs)
        assert 0 <= s < N_STATES


def test_action_index_maps_to_correct_torque():
    """Action index -> torque must match the 7 evenly spaced values in [-2, 2]."""
    expected = np.array([-2.0, -4.0 / 3, -2.0 / 3, 0.0, 2.0 / 3, 4.0 / 3, 2.0])
    assert N_ACTION_BINS == 7
    np.testing.assert_allclose(ACTION_VALUES, expected, atol=1e-9)
    for i, val in enumerate(expected):
        assert action_index_to_torque(i) == pytest.approx(val)
