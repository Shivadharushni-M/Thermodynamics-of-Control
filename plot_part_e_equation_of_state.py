"""
Part E plotting: reward-vs-alpha and entropy-vs-alpha (equation of state).

Uses the corrected, apples-to-apples entropy at FIXED reference states
(learning/temperature_sweep.py::recompute_entropy_at_fixed_states), not the
original per-run-top-states version. Reward is from the saved sweep summary
(reward is unaffected by the fixed-states correction -- it's a training
statistic, not tied to which states were selected for entropy evaluation).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from learning.temperature_sweep import ALPHAS, recompute_entropy_at_fixed_states

summary = np.load("results/temperature_sweep_summary.npz")
alphas = summary["alphas"]
mean_rewards = summary["mean_rewards"]

fixed_entropy_results = recompute_entropy_at_fixed_states()
mean_entropies_fixed = np.array([r["mean_entropy"] for r in fixed_entropy_results])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(alphas, mean_rewards, marker="o", color="tab:blue")
axes[0].set_xlabel("alpha (entropy temperature)")
axes[0].set_ylabel("Mean episode reward (final 100 episodes)")
axes[0].set_title("Reward vs. temperature")
axes[0].grid(True, alpha=0.3)

axes[1].plot(alphas, mean_entropies_fixed, marker="o", color="tab:orange")
axes[1].axhline(np.log(7), color="gray", linestyle="--", alpha=0.5, label="max entropy (log 7 = uniform over 7 actions)")
axes[1].set_xlabel("alpha (entropy temperature)")
axes[1].set_ylabel("Mean policy entropy at 10 fixed reference states (nats)")
axes[1].set_title("Entropy vs. temperature (fixed reference states)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle("Part E: Reward-Entropy Equation of State")
plt.tight_layout()
plt.savefig("results/plots/part_e_equation_of_state.png", dpi=150, bbox_inches="tight")
print("Plot saved to results/plots/part_e_equation_of_state.png")
print(f"alphas: {alphas.tolist()}")
print(f"mean_rewards: {mean_rewards.tolist()}")
print(f"mean_entropies (fixed states): {mean_entropies_fixed.tolist()}")
