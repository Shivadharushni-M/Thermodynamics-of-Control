"""
Tests for learning/soft_q_learning.py.
"""

import numpy as np
import pytest
from scipy.special import softmax
from learning.soft_q_learning import (
    select_action,
    soft_value,
    update_q,
    beta_schedule,
    check_plateau,
    train,
)


class ToyMDP:
    """
    Trivial 2-state, 2-action deterministic MDP with a known optimal policy:
    in state 0, action 0 self-loops with reward +1; action 1 switches to
    state 1 with reward -1. In state 1, action 1 self-loops with reward +1;
    action 0 switches to state 0 with reward -1. The optimal policy is
    therefore "self-loop" in both states: action 0 in state 0, action 1 in
    state 1 -- i.e. Q(0,0) > Q(0,1) and Q(1,1) > Q(1,0) at the fixed point.
    """

    n_states = 2
    n_actions = 2

    def __init__(self):
        self.s = 0

    def reset(self, seed=None):
        self.s = 0
        return self.s, {}

    def step(self, a):
        if self.s == 0:
            r, s_next = (1.0, 0) if a == 0 else (-1.0, 1)
        else:
            r, s_next = (1.0, 1) if a == 1 else (-1.0, 0)
        self.s = s_next
        return s_next, r, False, False, {}


def test_select_action_returns_valid_index_and_respects_probabilities():
    Q = np.array([[10.0, 0.0]])  # heavily favors action 0
    rng = np.random.default_rng(0)
    counts = np.zeros(2)
    for _ in range(500):
        a = select_action(Q, 0, alpha=0.1, rng=rng)
        assert a in (0, 1)
        counts[a] += 1
    # With alpha=0.1 and a Q-gap of 10, action 0 should be picked overwhelmingly.
    assert counts[0] > counts[1]


def test_soft_value_reduces_to_max_as_alpha_shrinks():
    """As alpha -> 0, alpha*logsumexp(Q/alpha) -> max(Q) (the hard Bellman value)."""
    Q_row = np.array([1.0, 3.0, 2.0])
    v_small_alpha = soft_value(Q_row, alpha=1e-3)
    assert v_small_alpha == pytest.approx(3.0, abs=1e-2)


def test_soft_value_exceeds_max_for_larger_alpha():
    """For alpha > 0, soft value (log-sum-exp) is always >= max(Q) (Jensen/LSE property)."""
    Q_row = np.array([1.0, 3.0, 2.0])
    v = soft_value(Q_row, alpha=0.5)
    assert v >= np.max(Q_row)


def test_beta_schedule_endpoints():
    schedule_length = 100
    assert beta_schedule(0, schedule_length, beta_start=0.1, beta_end=0.01) == pytest.approx(0.1)
    assert beta_schedule(schedule_length - 1, schedule_length, beta_start=0.1, beta_end=0.01) == pytest.approx(0.01)


def test_beta_schedule_independent_of_n_episodes_regression():
    """
    Regression test for a real bug: beta previously decayed relative to
    train()'s own n_episodes argument, so a short test run and the full
    run used different beta trajectories at the same episode number. Now
    the decay is tied to beta_schedule_length (fixed, default 2000),
    independent of n_episodes -- verify a short run (n_episodes=350) and a
    long run (n_episodes=2000) produce the IDENTICAL beta at episode 300
    when both use the same beta_schedule_length.
    """
    env_short = ToyMDP()
    env_long = ToyMDP()

    _, _, _, _, beta_history_short = train(
        env_short, n_episodes=350, max_steps=5, alpha=0.1, gamma=0.9,
        beta_start=0.1, beta_end=0.01, beta_schedule_length=2000, seed=0,
    )
    _, _, _, _, beta_history_long = train(
        env_long, n_episodes=2000, max_steps=5, alpha=0.1, gamma=0.9,
        beta_start=0.1, beta_end=0.01, beta_schedule_length=2000, seed=0,
    )

    beta_at_300_short_run = beta_history_short[300]
    beta_at_300_long_run = beta_history_long[300]
    print(f"beta at episode 300, n_episodes=350 run: {beta_at_300_short_run}")
    print(f"beta at episode 300, n_episodes=2000 run: {beta_at_300_long_run}")
    assert beta_at_300_short_run == pytest.approx(beta_at_300_long_run, abs=1e-12)
    # Sanity: should also match the direct schedule call, not just each other.
    assert beta_at_300_short_run == pytest.approx(beta_schedule(300, 2000, 0.1, 0.01), abs=1e-12)


def test_check_plateau_detects_flat_rewards():
    flat_rewards = [-10.0] * 250
    plateaued, rel = check_plateau(flat_rewards, window=100, threshold=0.02)
    assert plateaued
    assert rel == pytest.approx(0.0, abs=1e-9)


def test_check_plateau_false_when_still_improving_fast():
    # Rewards improving from -100 toward -10 in the second window.
    improving = [-100.0] * 100 + [-10.0] * 100
    plateaued, rel = check_plateau(improving, window=100, threshold=0.02)
    assert not plateaued
    assert rel > 0.02


def test_update_q_moves_toward_target():
    Q = np.zeros((2, 2))
    update_q(Q, s=0, a=0, r=1.0, s_next=1, alpha=0.5, gamma=0.9, beta=0.1)
    # target = 1.0 + 0.9*soft_value([0,0], alpha=0.5); Q starts at 0, so Q should move
    # toward target, staying strictly between 0 and target after one small step.
    target = 1.0 + 0.9 * soft_value(Q[1], alpha=0.5)
    assert 0.0 < Q[0, 0] < target + 1e-9


def test_toy_mdp_converges_to_correct_relative_q_ordering():
    """
    Sanity check on a trivial MDP with a known optimal policy: after training,
    the self-loop action must have strictly higher Q-value than the switch
    action in both states.
    """
    env = ToyMDP()
    Q, reward_history, visit_counts, plateau_info, beta_history = train(
        env,
        n_episodes=500,
        max_steps=50,
        alpha=0.1,      # low entropy temperature -> near-greedy soft policy
        gamma=0.9,
        beta_start=0.2,
        beta_end=0.05,
        beta_schedule_length=500,
        seed=0,
    )

    print(f"Toy MDP trained Q-table:\n{Q}")
    assert Q[0, 0] > Q[0, 1], "State 0: self-loop action should have higher Q than switch action"
    assert Q[1, 1] > Q[1, 0], "State 1: self-loop action should have higher Q than switch action"

    # The reward trend should also improve on average from early to late training.
    early_mean = np.mean(reward_history[:50])
    late_mean = np.mean(reward_history[-50:])
    assert late_mean > early_mean
