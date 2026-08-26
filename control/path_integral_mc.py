"""
Feynman-Kac / path-integral free-energy value function via Monte Carlo.

V(x, t) = -lambda * log( E[ exp(-1/lambda * integral_t^T [q(x) + 1/2 u'Ru] ds + phi(x_T)) ] )

Under the linearly-solvable control framework with u=0 (passive dynamics):
  lambda = sigma^2 / R = sigma^2  (since R=1)

The path-integral estimator uses N uncontrolled rollouts:
  V(x,t) = -lambda * log( (1/N) * sum_i exp(-1/lambda * cost_i) )

where cost_i is the PASSIVE (u=0) cost: integral q(x) dt + phi(x_T).

Control extraction: optimal u*(x,t) via finite-difference gradient of V.
"""

import numpy as np
from dynamics.linear_system import (
    A, B, Q, R, Q_F, SIGMA, DT, N_STEPS, rollout_uncontrolled, rollout_uncontrolled_batch
)

# lambda = sigma^2 / R = sigma^2 (R=1 scalar)
LAMBDA = SIGMA ** 2  # = 0.09


def estimate_value(x0, t0, n_samples=2000, dt=DT, n_steps=N_STEPS, rng=None):
    """
    Monte Carlo estimate of V(x0, t0) under uncontrolled dynamics.

    Returns scalar value estimate.
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    # Number of remaining steps from t0
    k0 = int(round(t0 / dt))
    remaining_steps = n_steps - k0
    if remaining_steps <= 0:
        return float(x0 @ Q_F @ x0)

    costs = rollout_uncontrolled_batch(
        x0, n_samples, dt=dt, n_steps=remaining_steps, sigma=SIGMA, rng=rng
    )

    # Feynman-Kac formula: V = -lambda * log( E[exp(-cost/lambda)] )
    # Use log-sum-exp for numerical stability
    neg_costs_over_lambda = -costs / LAMBDA
    log_mean_exp = (
        np.max(neg_costs_over_lambda)
        + np.log(np.mean(np.exp(neg_costs_over_lambda - np.max(neg_costs_over_lambda))))
    )
    V = -LAMBDA * log_mean_exp
    return float(V)


def estimate_optimal_control(x0, t0, eps=1e-3, n_samples=2000, dt=DT, n_steps=N_STEPS, rng=None):
    """
    Extract optimal control u*(x0, t0) from the value function gradient.

    u* = -(1/R) * B' * grad_x V(x, t)

    Gradient computed via central finite differences.
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    nx = len(x0)
    grad_V = np.zeros(nx)

    for i in range(nx):
        e = np.zeros(nx)
        e[i] = eps
        V_plus = estimate_value(x0 + e, t0, n_samples=n_samples, dt=dt, n_steps=n_steps, rng=rng)
        V_minus = estimate_value(x0 - e, t0, n_samples=n_samples, dt=dt, n_steps=n_steps, rng=rng)
        grad_V[i] = (V_plus - V_minus) / (2 * eps)

    # Optimal control: u* = -(1/R) B' grad_x V
    R_scalar = float(R[0, 0])
    u_star = -(1.0 / R_scalar) * (B.T @ grad_V)
    # Sanity clip: a finite-difference gradient of a noisy MC value estimate
    # can blow up when importance weights degenerate (see path-integral MC
    # degeneracy note in writeup.md). Clip to a physically reasonable range.
    u_clipped = float(np.clip(u_star[0], -10.0, 10.0))
    return u_clipped


def run_path_integral_controlled(x0, dt=DT, n_steps=N_STEPS, n_samples=2000, rng=None):
    """
    Run full trajectory under path-integral derived control.
    At each step, compute u* via finite-difference gradient.
    Returns (xs, us, total_cost).
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    x = x0.copy().reshape(2)
    xs = np.zeros((n_steps + 1, 2))
    us = np.zeros((n_steps, 1))
    xs[0] = x
    running_cost = 0.0
    sqrt_dt = np.sqrt(dt)

    for k in range(n_steps):
        t = k * dt
        u_star = estimate_optimal_control(
            x, t, n_samples=n_samples, dt=dt, n_steps=n_steps, rng=rng
        )

        running_cost += (x @ Q @ x + 0.5 * u_star**2 * float(R[0, 0])) * dt

        drift = A @ x + B.flatten() * u_star
        # Deterministic trajectory for the PI-controlled rollout (matches MPC comparison)
        x = x + drift * dt
        xs[k + 1] = x
        us[k] = u_star

    terminal_cost = x @ Q_F @ x
    total_cost = running_cost + terminal_cost

    return xs, us, total_cost
