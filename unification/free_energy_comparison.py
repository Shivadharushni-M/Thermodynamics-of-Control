"""
Part D: Unification comparison (exploratory, per SPEC.md).

Compares three independently-computed free-energy-shaped quantities on the
same 20 test states of the Part A linear system:
  1. V_control(x): Part A's path-integral Monte Carlo value (control/path_integral_mc.py, reused as-is)
  2. V_RL(x): soft state-value from a SMALL, quick soft-Q analog trained on
     Part A's dynamics with reward = -cost (reuses learning/soft_q_learning.py's
     generic tabular trainer -- deliberately coarse/small, not Part B's rigor)
  3. Surprise(x): -log p(x) under a Gaussian fit to the distribution of
     states visited during the soft-Q training (Part C's surprisal approach,
     generalized to 2D via a fitted multivariate normal)

This is explicitly exploratory. A weak or inconsistent correlation is an
acceptable, honestly-reported outcome, not something to force or debug into
a stronger result.
"""

import numpy as np
from scipy.stats import pearsonr, multivariate_normal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dynamics.linear_system import A, B, Q, R, Q_F, SIGMA, DT
from control.path_integral_mc import estimate_value
from learning.soft_q_learning import train as sq_train, soft_value

SEED = 7
N_TEST_STATES = 20
STATE_RANGE = 2.5          # test states and training-region range: [-STATE_RANGE, STATE_RANGE]^2
N_POS_BINS = 15
N_VEL_BINS = 15
N_ACTIONS = 5
ACTION_RANGE = 3.0
N_TRAIN_EPISODES = 500     # deliberately small/quick -- a comparison analog, not Part B's rigor
MAX_STEPS_PER_EPISODE = 100
ALPHA = 0.5
GAMMA = 0.98

ACTION_VALUES = np.linspace(-ACTION_RANGE, ACTION_RANGE, N_ACTIONS)
POS_EDGES = np.linspace(-STATE_RANGE, STATE_RANGE, N_POS_BINS + 1)
VEL_EDGES = np.linspace(-STATE_RANGE, STATE_RANGE, N_VEL_BINS + 1)


def discretize_linear_state(x):
    x1c = np.clip(x[0], -STATE_RANGE, STATE_RANGE - 1e-9)
    x2c = np.clip(x[1], -STATE_RANGE, STATE_RANGE - 1e-9)
    pos_bin = int(np.clip(np.digitize(x1c, POS_EDGES) - 1, 0, N_POS_BINS - 1))
    vel_bin = int(np.clip(np.digitize(x2c, VEL_EDGES) - 1, 0, N_VEL_BINS - 1))
    return pos_bin * N_VEL_BINS + vel_bin


class LinearSystemDiscreteEnv:
    """Minimal discretized wrapper around the Part A linear SDE for a quick soft-Q analog."""

    n_states = N_POS_BINS * N_VEL_BINS
    n_actions = N_ACTIONS

    def __init__(self, rng, max_steps=MAX_STEPS_PER_EPISODE):
        self.rng = rng
        self.max_steps = max_steps
        self.x = np.zeros(2)
        self.step_count = 0
        self.visited_states = []  # continuous (x1,x2) history, for the surprise model fit

    def reset(self, seed=None):
        self.x = self.rng.uniform(-STATE_RANGE, STATE_RANGE, size=2)
        self.step_count = 0
        self.visited_states.append(self.x.copy())
        return discretize_linear_state(self.x), {}

    def step(self, action_idx):
        u = ACTION_VALUES[action_idx]
        sqrt_dt = np.sqrt(DT)
        dW = self.rng.standard_normal() * sqrt_dt
        drift = A @ self.x + B.flatten() * u
        noise = B.flatten() * SIGMA * dW
        running_cost = (self.x @ Q @ self.x + 0.5 * u ** 2 * float(R[0, 0])) * DT

        self.x = self.x + drift * DT + noise
        self.step_count += 1
        self.visited_states.append(self.x.copy())

        truncated = self.step_count >= self.max_steps
        cost = running_cost + (self.x @ Q_F @ self.x if truncated else 0.0)
        reward = -cost
        return discretize_linear_state(self.x), reward, False, truncated, {}


def main():
    rng_states = np.random.default_rng(SEED)
    test_states = rng_states.uniform(-STATE_RANGE, STATE_RANGE, size=(N_TEST_STATES, 2))

    print("=" * 70)
    print("Part D: Unification comparison (exploratory)")
    print("=" * 70)
    print(f"{N_TEST_STATES} shared test states (seed={SEED}):")
    print(np.round(test_states, 3))

    # --- 1. V_control via Part A's existing path-integral MC estimator ---
    print()
    print("Computing V_control(x) via control/path_integral_mc.py (reused as-is)...")
    rng_pi = np.random.default_rng(SEED)
    v_control = np.array([
        estimate_value(x, t0=0.0, n_samples=2000, rng=rng_pi) for x in test_states
    ])
    print(f"V_control: {np.round(v_control, 3)}")

    # --- 2. Small soft-Q analog trained on Part A dynamics, reward=-cost ---
    print()
    print(f"Training small soft-Q analog ({N_TRAIN_EPISODES} episodes, "
          f"{N_POS_BINS}x{N_VEL_BINS}={LinearSystemDiscreteEnv.n_states} states, "
          f"{N_ACTIONS} actions)...")
    rng_env = np.random.default_rng(SEED)
    env = LinearSystemDiscreteEnv(rng_env)
    Q_rl, reward_history, visit_counts, plateau_info, beta_history = sq_train(
        env, n_episodes=N_TRAIN_EPISODES, max_steps=MAX_STEPS_PER_EPISODE,
        alpha=ALPHA, gamma=GAMMA, beta_start=0.1, beta_end=0.01,
        beta_schedule_length=N_TRAIN_EPISODES, seed=SEED,
    )
    print(f"  mean reward first 50 episodes: {np.mean(reward_history[:50]):.3f}")
    print(f"  mean reward last 50 episodes:  {np.mean(reward_history[-50:]):.3f}")
    print(f"  states visited: {np.count_nonzero(visit_counts)}/{env.n_states}")

    v_rl = np.array([
        soft_value(Q_rl[discretize_linear_state(x)], ALPHA) for x in test_states
    ])
    print(f"V_RL: {np.round(v_rl, 3)}")

    # --- 3. Surprise via a Gaussian (multivariate normal) fit to visited states ---
    print()
    visited = np.array(env.visited_states)
    mean_visited = visited.mean(axis=0)
    cov_visited = np.cov(visited.T)
    print(f"Fitted visited-state Gaussian: mean={np.round(mean_visited, 3)}, "
          f"cov=\n{np.round(cov_visited, 4)}")
    mvn = multivariate_normal(mean=mean_visited, cov=cov_visited)
    surprise = -mvn.logpdf(test_states)
    print(f"Surprise: {np.round(surprise, 3)}")

    # --- Correlation matrix ---
    print()
    print("=" * 70)
    print("Pearson correlation matrix (V_control, V_RL, Surprise)")
    print("=" * 70)
    quantities = {"V_control": v_control, "V_RL": v_rl, "Surprise": surprise}
    names = list(quantities.keys())
    corr_matrix = np.eye(3)
    pvalue_matrix = np.zeros((3, 3))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if i == j:
                pvalue_matrix[i, j] = 0.0
                continue
            r, p = pearsonr(quantities[ni], quantities[nj])
            corr_matrix[i, j] = r
            pvalue_matrix[i, j] = p

    print("Correlation matrix:")
    print(f"{'':12s}" + "".join(f"{n:>12s}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:12s}" + "".join(f"{corr_matrix[i, j]:12.4f}" for j in range(3)))

    print()
    print("Pairwise correlations with p-values:")
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        print(f"  {names[i]} vs {names[j]}: r={corr_matrix[i, j]:.4f}  p={pvalue_matrix[i, j]:.4f}")

    # --- Plot: pairwise scatter of the three quantities, normalized to [0,1] ---
    def normalize(v):
        return (v - v.min()) / (v.max() - v.min() + 1e-12)

    v_control_n, v_rl_n, surprise_n = normalize(v_control), normalize(v_rl), normalize(surprise)
    pairs = [
        (v_control_n, v_rl_n, "V_control (norm)", "V_RL (norm)", corr_matrix[0, 1]),
        (v_control_n, surprise_n, "V_control (norm)", "Surprise (norm)", corr_matrix[0, 2]),
        (v_rl_n, surprise_n, "V_RL (norm)", "Surprise (norm)", corr_matrix[1, 2]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (xv, yv, xlabel, ylabel, r) in zip(axes, pairs):
        ax.scatter(xv, yv, color="tab:blue")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"r={r:.3f}")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Part D: Unification comparison across 20 shared test states (normalized to [0,1])")
    plt.tight_layout()
    plt.savefig("results/plots/part_d_unification.png", dpi=150, bbox_inches="tight")
    print()
    print("Plot saved to results/plots/part_d_unification.png")


if __name__ == "__main__":
    main()
