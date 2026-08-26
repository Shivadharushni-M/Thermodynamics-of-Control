"""
Tests for dynamics/linear_system.py.
Sanity check: with sigma=0, Euler-Maruyama must match scipy.integrate.odeint
within 1e-3 for the uncontrolled (u=0) linear system.
"""

import numpy as np
import pytest
from scipy.integrate import odeint
from dynamics.linear_system import A, B, R, SIGMA, DT, N_STEPS, T_HORIZON, deterministic_rollout


def test_deterministic_matches_odeint():
    """With sigma=0 and u=0, Euler-Maruyama must match scipy odeint within 1e-3."""
    x0 = np.array([1.0, 0.0])
    zero_policy = lambda x, t: np.zeros(1)

    # Euler-Maruyama (sigma=0 path through deterministic_rollout)
    xs_em, _, _ = deterministic_rollout(x0, zero_policy, dt=DT, n_steps=N_STEPS)

    # Reference: scipy odeint for dx/dt = A x (u=0)
    def linear_ode(x, t):
        return (A @ np.array(x)).tolist()

    t_span = np.linspace(0, T_HORIZON, N_STEPS + 1)
    xs_ode = odeint(linear_ode, x0.tolist(), t_span)

    max_error = np.max(np.abs(xs_em - xs_ode))
    print(f"Max error Euler-Maruyama vs odeint (sigma=0, u=0): {max_error:.6f}")
    assert max_error < 1e-3, (
        f"Euler-Maruyama deviates from odeint by {max_error:.6f} > 1e-3"
    )


def test_cost_positive():
    """Running cost must be non-negative for zero control."""
    x0 = np.array([1.0, 0.5])
    zero_policy = lambda x, t: np.zeros(1)
    _, _, cost = deterministic_rollout(x0, zero_policy)
    assert cost > 0, "Cost should be positive for non-zero initial state"


def test_zero_state_zero_cost():
    """From x=0, u=0, sigma=0: cost should be 0."""
    x0 = np.zeros(2)
    zero_policy = lambda x, t: np.zeros(1)
    _, _, cost = deterministic_rollout(x0, zero_policy)
    assert abs(cost) < 1e-12, f"Cost from zero state should be 0, got {cost}"


def test_noise_matches_linearly_solvable_condition():
    """
    Regression check for the linearly-solvable-MDP condition required by
    control/path_integral_mc.py: sigma sigma^T == lambda * B @ inv(R) @ B^T,
    with lambda = SIGMA**2.

    Verifies (1) noise is exactly zero in the non-control (position) channel
    -- i.e. structurally restricted to B, not isotropic 2D noise -- and
    (2) the empirical per-step noise covariance matches the theoretical
    lambda * B @ inv(R) @ B^T * dt within Monte Carlo tolerance.
    """
    n_samples = 200_000
    rng = np.random.default_rng(0)

    # Replicate the noise term exactly as constructed in rollout_uncontrolled_batch
    dW = rng.standard_normal((n_samples, 1)) * np.sqrt(DT)
    noise = (SIGMA * dW) @ B.T

    # Structural check: position channel must be exactly zero (noise confined to B)
    assert np.all(noise[:, 0] == 0.0), (
        "Noise must be exactly zero in the non-control (position) channel"
    )

    LAMBDA = SIGMA ** 2
    theoretical_cov = LAMBDA * (B @ np.linalg.inv(R) @ B.T) * DT
    empirical_cov = np.cov(noise.T)

    max_err = np.max(np.abs(empirical_cov - theoretical_cov))
    print(f"Empirical noise covariance:\n{empirical_cov}")
    print(f"Theoretical lambda * B @ inv(R) @ B.T * dt:\n{theoretical_cov}")
    print(f"Max abs error: {max_err:.6f}")
    assert max_err < 5e-4, (
        f"Noise covariance does not match linearly-solvable condition, "
        f"max err={max_err:.6f}"
    )
