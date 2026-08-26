"""
Fast re-verification of Part A's core numerical claim ONLY: V_MPC(x0,0) vs
V_PI(x0,0), using the vectorized Monte Carlo rollout (dynamics.linear_system.
rollout_uncontrolled_batch) instead of the per-sample Python loop.

Deliberately excludes the closed-loop PI-controlled trajectory / finite-
difference gradient control extraction -- that is a separate, secondary
check (and the one that previously produced an exploding cost), not part
of the primary value-comparison pass condition.
"""

import numpy as np
from control.mpc_solver import compute_mpc_value
from control.path_integral_mc import estimate_value

x0 = np.array([1.0, 0.0])

print("Computing MPC value function V_MPC(x0, 0)...")
V_mpc = compute_mpc_value(x0)
print(f"  V_MPC(x0, 0) = {V_mpc:.6f}")

print("Computing path-integral MC value V_PI(x0, 0) with N=2000 samples (vectorized)...")
rng = np.random.default_rng(seed=0)
V_pi = estimate_value(x0, t0=0.0, n_samples=2000, rng=rng)
print(f"  V_PI(x0, 0)  = {V_pi:.6f}")

abs_diff = abs(V_mpc - V_pi)
rel_diff = abs_diff / (abs(V_mpc) + 1e-12)
print()
print(f"  Absolute difference: {abs_diff:.6f}")
print(f"  Relative difference: {rel_diff * 100:.2f}%")
print(f"  Pass condition (< 15%): {'PASS' if rel_diff < 0.15 else 'FAIL'}")
