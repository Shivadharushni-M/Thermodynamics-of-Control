"""
Part B training script: trains the tabular soft Q-learning agent on the
discretized Pendulum-v1 for the full 2000-episode budget, saves the trained
Q-table and training history to disk, and generates the reward-curve plot.

Reproduces the Checkpoint 3 result from the project's development history.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from learning.pendulum_env import DiscretePendulumEnv
from learning.soft_q_learning import train

N_EPISODES = 2000
ALPHA = 0.5
GAMMA = 0.98
BETA_START = 0.1
BETA_END = 0.01
SEED = 0


def main():
    env = DiscretePendulumEnv()
    Q, reward_history, visit_counts, plateau_info, beta_history = train(
        env, n_episodes=N_EPISODES, max_steps=200, alpha=ALPHA, gamma=GAMMA,
        beta_start=BETA_START, beta_end=BETA_END, beta_schedule_length=N_EPISODES,
        seed=SEED, verbose_every=500,
    )
    env.close()

    rh = np.array(reward_history)
    np.save("results/q_table.npy", Q)
    np.save("results/reward_history.npy", rh)
    np.save("results/visit_counts.npy", visit_counts)

    print()
    print("--- Full training summary ---")
    for start in range(0, N_EPISODES, 200):
        chunk = rh[start:start + 200]
        print(f"episodes {start + 1:>4}-{start + 200:<4}: mean={chunk.mean():8.2f}  std={chunk.std():7.2f}")

    print()
    print(f"plateau_info: {plateau_info}")
    print(f"final rolling_mean_reward(last 100) = {rh[-100:].mean():.2f}")
    print(f"Q-table stats: min={Q.min():.3f} max={Q.max():.3f} nonzero={np.count_nonzero(Q)}/{Q.size}")
    print(f"states visited: {np.count_nonzero(visit_counts)}/{env.n_states}")
    print(f"total episodes trained: {len(reward_history)}")

    # Reward curve plot: raw episode reward + 100-episode rolling mean
    episodes = np.arange(1, len(rh) + 1)
    window = 100
    rolling_mean = np.array([
        rh[max(0, i - window):i].mean() for i in range(1, len(rh) + 1)
    ])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, rh, color="tab:blue", alpha=0.25, linewidth=0.8, label="Episode reward")
    ax.plot(episodes, rolling_mean, color="tab:orange", linewidth=2.0, label=f"{window}-episode rolling mean")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total episode reward")
    ax.set_title("Part B: Soft Q-Learning Training Reward (Discretized Pendulum-v1)\n"
                 f"alpha={ALPHA}, gamma={GAMMA}, beta: {BETA_START}->{BETA_END} over {N_EPISODES} episodes")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/plots/part_b_reward_curve.png", dpi=150, bbox_inches="tight")
    print()
    print("Plot saved to results/plots/part_b_reward_curve.png")


if __name__ == "__main__":
    main()
