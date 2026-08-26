"""
Finite-horizon LQR/MPC via CVXPY.
Receding horizon of 20 steps, re-solved at each timestep.
Discrete-time QP formulation.
"""

import numpy as np
import cvxpy as cp
from dynamics.linear_system import A, B, Q, R, Q_F, DT, N_STEPS, T_HORIZON

HORIZON = 20  # MPC receding horizon steps


def discretize_system(dt=DT):
    """Zero-order hold discretization: x[k+1] = Ad x[k] + Bd u[k]."""
    # For small dt, first-order Euler is consistent with the SDE discretization
    Ad = np.eye(2) + A * dt
    Bd = B * dt
    return Ad, Bd


def solve_mpc_step(x_current, t_current, dt=DT, n_steps_remaining=None):
    """
    Solve MPC QP for one step. Returns optimal first control action.
    Uses CVXPY direct QP over the receding horizon.
    """
    Ad, Bd = discretize_system(dt)
    horizon = HORIZON

    if n_steps_remaining is not None:
        horizon = min(HORIZON, n_steps_remaining)
    if horizon == 0:
        return np.zeros(1)

    x = cp.Variable((2, horizon + 1))
    u = cp.Variable((1, horizon))

    cost = 0.0
    constraints = [x[:, 0] == x_current]

    for k in range(horizon):
        cost += cp.quad_form(x[:, k], Q) * dt
        cost += 0.5 * cp.quad_form(u[:, k], R) * dt
        constraints.append(x[:, k + 1] == Ad @ x[:, k] + Bd @ u[:, k])

    cost += cp.quad_form(x[:, horizon], Q_F)

    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return np.zeros(1)

    return u[:, 0].value


def run_mpc(x0, dt=DT, n_steps=N_STEPS, sigma=0.0, rng=None):
    """
    Run full MPC closed-loop simulation.
    sigma=0 by default (deterministic); set sigma>0 for stochastic.
    Returns (xs, us, total_cost).
    """
    if rng is None and sigma > 0:
        rng = np.random.default_rng()

    x = x0.copy().reshape(2)
    xs = np.zeros((n_steps + 1, 2))
    us = np.zeros((n_steps, 1))
    xs[0] = x
    running_cost = 0.0
    sqrt_dt = np.sqrt(dt)

    for k in range(n_steps):
        remaining = n_steps - k
        u = solve_mpc_step(x, k * dt, dt=dt, n_steps_remaining=remaining)
        u_scalar = float(u[0]) if u is not None else 0.0

        running_cost += (x @ Q @ x + 0.5 * u_scalar**2 * float(R[0, 0])) * dt

        drift = (A @ x + B.flatten() * u_scalar)
        if sigma > 0 and rng is not None:
            noise = sigma * rng.standard_normal(2) * sqrt_dt
        else:
            noise = np.zeros(2)

        x = x + drift * dt + noise
        xs[k + 1] = x
        us[k] = u_scalar

    terminal_cost = x @ Q_F @ x
    total_cost = running_cost + terminal_cost

    return xs, us, total_cost


def compute_mpc_value(x0, dt=DT, n_steps=N_STEPS):
    """
    Compute V_MPC(x0, 0) = total cost under MPC (deterministic).
    This is the control-theoretic value function estimate.
    """
    _, _, cost = run_mpc(x0, dt=dt, n_steps=n_steps, sigma=0.0)
    return cost
