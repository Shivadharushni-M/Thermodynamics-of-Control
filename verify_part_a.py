"""
Part A verification script.
Runs MPC and path-integral MC on x0=[1.0, 0.0], prints values and difference,
plots trajectories to results/plots/part_a_trajectory_comparison.png.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from control.mpc_solver import compute_mpc_value, run_mpc
from control.path_integral_mc import estimate_value, run_path_integral_controlled
from dynamics.linear_system import DT, N_STEPS, T_HORIZON

x0 = np.array([1.0, 0.0])

print("=" * 60)
print("Part A Verification: MPC vs Path-Integral Monte Carlo")
print("=" * 60)
print(f"Initial state: x0 = {x0}")
print(f"System: A=[[0,1],[0,-0.1]], B=[[0],[1]], sigma=0.3")
print(f"T={T_HORIZON}, dt={DT}, horizon steps={N_STEPS}")
print()

# --- MPC value ---
print("Computing MPC value function V_MPC(x0, 0)...")
V_mpc = compute_mpc_value(x0)
print(f"  V_MPC(x0, 0) = {V_mpc:.6f}")

# --- Path-integral MC value ---
print("Computing path-integral MC value V_PI(x0, 0) with N=2000 samples...")
rng = np.random.default_rng(seed=0)
V_pi = estimate_value(x0, t0=0.0, n_samples=2000, rng=rng)
print(f"  V_PI(x0, 0)  = {V_pi:.6f}")

# --- Comparison ---
abs_diff = abs(V_mpc - V_pi)
rel_diff = abs_diff / (abs(V_mpc) + 1e-12)
print()
print(f"  Absolute difference: {abs_diff:.6f}")
print(f"  Relative difference: {rel_diff * 100:.2f}%")
pass_cond = rel_diff < 0.15
print(f"  Pass condition (< 15%): {'PASS' if pass_cond else 'FAIL'}")
print()

# --- Trajectories ---
print("Running MPC closed-loop trajectory (deterministic)...")
xs_mpc, us_mpc, cost_mpc = run_mpc(x0, sigma=0.0)
print(f"  MPC total cost (closed-loop): {cost_mpc:.6f}")

print("Running path-integral controlled trajectory (deterministic rollout)...")
xs_pi, us_pi, cost_pi = run_path_integral_controlled(x0, n_samples=500, rng=np.random.default_rng(seed=1))
print(f"  PI-control total cost (closed-loop): {cost_pi:.6f}")

# --- Plot ---
t_span = np.linspace(0, T_HORIZON, N_STEPS + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Part A: MPC vs Path-Integral Control Trajectories\n"
             f"x0=[1.0, 0.0], V_MPC={V_mpc:.3f}, V_PI={V_pi:.3f}, "
             f"rel.diff={rel_diff*100:.1f}%", fontsize=11)

axes[0, 0].plot(t_span, xs_mpc[:, 0], label="MPC", color="tab:blue")
axes[0, 0].plot(t_span, xs_pi[:, 0], label="Path-Integral", color="tab:orange", linestyle="--")
axes[0, 0].set_ylabel("x1 (position)")
axes[0, 0].set_title("State x1")
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(t_span, xs_mpc[:, 1], label="MPC", color="tab:blue")
axes[0, 1].plot(t_span, xs_pi[:, 1], label="Path-Integral", color="tab:orange", linestyle="--")
axes[0, 1].set_ylabel("x2 (velocity)")
axes[0, 1].set_title("State x2")
axes[0, 1].legend()
axes[0, 1].grid(True)

t_ctrl = np.linspace(0, T_HORIZON - DT, N_STEPS)
axes[1, 0].step(t_ctrl, us_mpc[:, 0], label="MPC", color="tab:blue")
axes[1, 0].step(t_ctrl, us_pi[:, 0], label="Path-Integral", color="tab:orange", linestyle="--")
axes[1, 0].set_xlabel("Time (s)")
axes[1, 0].set_ylabel("Control u")
axes[1, 0].set_title("Control Input")
axes[1, 0].legend()
axes[1, 0].grid(True)

axes[1, 1].plot(xs_mpc[:, 0], xs_mpc[:, 1], label="MPC", color="tab:blue")
axes[1, 1].plot(xs_pi[:, 0], xs_pi[:, 1], label="Path-Integral", color="tab:orange", linestyle="--")
axes[1, 1].scatter([x0[0]], [x0[1]], color="red", zorder=5, label="x0")
axes[1, 1].set_xlabel("x1")
axes[1, 1].set_ylabel("x2")
axes[1, 1].set_title("Phase Portrait")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig("results/plots/part_a_trajectory_comparison.png", dpi=150, bbox_inches="tight")
print("Plot saved to results/plots/part_a_trajectory_comparison.png")
print()
print("=" * 60)
print("PART A SUMMARY")
print("=" * 60)
print(f"V_MPC(x0,0)     = {V_mpc:.6f}")
print(f"V_PI(x0,0)      = {V_pi:.6f}")
print(f"Absolute error  = {abs_diff:.6f}")
print(f"Relative error  = {rel_diff*100:.2f}%")
print(f"Pass (< 15%)    = {pass_cond}")
