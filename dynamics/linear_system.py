"""
Linear SDE: dx = (A x + B u) dt + B sigma dW, dW a SCALAR Wiener process.
Euler-Maruyama integration.

Parameters (per spec):
  A = [[0,1],[0,-0.1]], B = [[0],[1]], sigma = 0.3
  Q = I, R = 1, Q_f = 10*I, T = 2.0, dt = 0.02

Noise is restricted to the control channel (scaled by B), not applied as an
independent isotropic 2D Wiener process. This is required for the
linearly-solvable-MDP condition used by control/path_integral_mc.py:
sigma sigma^T == lambda * B R^-1 B^T. Both sides must be rank-1 matrices in
the same direction (B B^T); an isotropic 2D noise term (independent noise on
both position and velocity) has full rank and can never satisfy this for any
lambda, no matter how it's scaled.
"""

import numpy as np

# System constants
A = np.array([[0.0, 1.0], [0.0, -0.1]])
B = np.array([[0.0], [1.0]])
SIGMA = 0.3
Q = np.eye(2)
R = np.array([[1.0]])
Q_F = 10.0 * np.eye(2)
T_HORIZON = 2.0
DT = 0.02
N_STEPS = int(T_HORIZON / DT)  # 100 steps


def rollout(x0, policy, dt=DT, n_steps=N_STEPS, sigma=SIGMA, rng=None):
    """
    Roll out the SDE from x0 under a control policy.

    policy: callable(x, t) -> u (scalar or (1,) array)
    Returns:
      xs: (n_steps+1, 2) state trajectory
      us: (n_steps, 1) control inputs
      cost: accumulated running cost + terminal cost
    """
    if rng is None:
        rng = np.random.default_rng()

    x = x0.copy().reshape(2)
    xs = np.zeros((n_steps + 1, 2))
    us = np.zeros((n_steps, 1))
    xs[0] = x

    running_cost = 0.0
    sqrt_dt = np.sqrt(dt)

    for k in range(n_steps):
        t = k * dt
        u = np.atleast_1d(np.squeeze(policy(x, t)))
        u_scalar = float(u[0]) if u.ndim > 0 else float(u)

        # Running cost: x'Qx + 0.5 * u'Ru
        running_cost += (x @ Q @ x + 0.5 * u_scalar**2 * float(R[0, 0])) * dt

        # Euler-Maruyama step
        drift = A @ x + B.flatten() * u_scalar
        # Noise restricted to the control channel: B * sigma * dW, dW scalar.
        dW = rng.standard_normal() * sqrt_dt
        noise = B.flatten() * sigma * dW
        x = x + drift * dt + noise
        xs[k + 1] = x
        us[k] = u_scalar

    # Terminal cost
    terminal_cost = x @ Q_F @ x
    total_cost = running_cost + terminal_cost

    return xs, us, total_cost


def rollout_uncontrolled(x0, dt=DT, n_steps=N_STEPS, sigma=SIGMA, rng=None):
    """Roll out with u=0. Returns (xs, cost)."""
    zero_policy = lambda x, t: np.zeros(1)
    xs, us, cost = rollout(x0, zero_policy, dt=dt, n_steps=n_steps, sigma=sigma, rng=rng)
    return xs, cost


def rollout_uncontrolled_batch(x0, n_samples, dt=DT, n_steps=N_STEPS, sigma=SIGMA, rng=None):
    """
    Vectorized uncontrolled (u=0) rollout of n_samples trajectories at once.

    Same dynamics/cost as rollout_uncontrolled, but batched over samples via
    NumPy array ops instead of a Python loop per-sample -- this is the
    performance-critical path for Monte Carlo estimators (path_integral_mc.py)
    that need thousands of independent rollouts per value/gradient evaluation.

    Returns costs: (n_samples,) array of total (running + terminal) cost.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.tile(x0.reshape(1, 2), (n_samples, 1))  # (n_samples, 2)
    running_cost = np.zeros(n_samples)
    sqrt_dt = np.sqrt(dt)

    for k in range(n_steps):
        # u=0 for all samples -> running cost is just x'Qx * dt
        running_cost += np.einsum("ni,ij,nj->n", x, Q, x) * dt
        drift = x @ A.T  # (n_samples,2) @ (2,2) == A @ x per row
        # Noise restricted to the control channel: B * sigma * dW, dW scalar per sample.
        dW = rng.standard_normal((n_samples, 1)) * sqrt_dt
        noise = (sigma * dW) @ B.T  # (n_samples,1) @ (1,2) -> (n_samples,2)
        x = x + drift * dt + noise

    terminal_cost = np.einsum("ni,ij,nj->n", x, Q_F, x)
    return running_cost + terminal_cost


def deterministic_rollout(x0, policy, dt=DT, n_steps=N_STEPS):
    """Deterministic rollout (sigma=0). Used for ODE comparison."""
    zero_noise_rng = None

    x = x0.copy().reshape(2)
    xs = np.zeros((n_steps + 1, 2))
    us = np.zeros((n_steps, 1))
    xs[0] = x
    running_cost = 0.0

    for k in range(n_steps):
        t = k * dt
        u = np.atleast_1d(np.squeeze(policy(x, t)))
        u_scalar = float(u[0]) if u.ndim > 0 else float(u)
        running_cost += (x @ Q @ x + 0.5 * u_scalar**2 * float(R[0, 0])) * dt
        drift = A @ x + B.flatten() * u_scalar
        x = x + drift * dt
        xs[k + 1] = x
        us[k] = u_scalar

    terminal_cost = x @ Q_F @ x
    return xs, us, running_cost + terminal_cost
