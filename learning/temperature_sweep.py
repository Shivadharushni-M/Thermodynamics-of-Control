"""
Part E: temperature sweep / reward-entropy equation of state.

Retrains soft Q-learning (reusing learning/soft_q_learning.py::train and
learning/pendulum_env.py::DiscretePendulumEnv as-is -- no duplication, no
modification) at several entropy-temperature (alpha) values, and studies
how final reward and policy entropy trade off -- the RL analogue of a
thermodynamic equation of state (how macroscopic properties vary with
temperature).

Does NOT modify or touch any Part A-D code, tests, or saved results.
"""

import numpy as np
from scipy.special import softmax
from scipy.stats import entropy as shannon_entropy

from learning.pendulum_env import DiscretePendulumEnv
from learning.soft_q_learning import train

ALPHAS = [0.1, 0.3, 0.5, 1.0, 2.0]
N_EPISODES = 1000          # shorter than Part B's 2000 -- 5 separate runs; the
                            # trend across alpha is the finding, not any single
                            # run's individual convergence/optimality.
GAMMA = 0.98
BETA_START = 0.1
BETA_END = 0.01
SEED = 0                   # same seed across all 5 runs -- isolates the effect
                            # of alpha alone (env resets, beta schedule, gamma held fixed)
N_TOP_STATES = 10

# Fixed reference states for cross-temperature entropy comparison: the same
# 10 most-visited states identified in Part B's original alpha=0.5 run
# (learning/boltzmann_verification.py output), reused here so entropy is
# compared at the SAME states across all 5 alpha values -- not each run's
# own most-visited states, which would differ by alpha (a low-alpha/greedy
# run and a high-alpha/near-uniform run visit different states most often,
# making a per-run "top-10" comparison apples-to-oranges across temperature).
FIXED_REFERENCE_STATES = [275, 299, 251, 323, 324, 300, 276, 226, 252, 225]


def compute_policy_entropy(Q, state_idx, alpha):
    """
    H(pi(.|s)) = -sum_a pi(a|s) log pi(a|s), where pi(.|s) = softmax(Q[s]/alpha).
    Natural log (nats), via scipy.stats.entropy -- consistent with the KL
    divergence computation already used in learning/boltzmann_verification.py.
    """
    probs = softmax(Q[state_idx] / alpha)
    return shannon_entropy(probs)


def run_sweep():
    results = []
    for alpha in ALPHAS:
        print(f"\n{'=' * 70}\nTraining at alpha={alpha}\n{'=' * 70}", flush=True)
        env = DiscretePendulumEnv()
        Q, reward_history, visit_counts, plateau_info, beta_history = train(
            env, n_episodes=N_EPISODES, max_steps=200, alpha=alpha, gamma=GAMMA,
            beta_start=BETA_START, beta_end=BETA_END, beta_schedule_length=N_EPISODES,
            seed=SEED, verbose_every=250,
        )
        env.close()

        rh = np.array(reward_history)
        mean_reward_final100 = float(rh[-100:].mean())

        # Fresh per-run top-10 most-visited states (NOT Part B's saved
        # visit_counts.npy, which is specific to the alpha=0.5 run).
        top_states = np.argsort(visit_counts)[::-1][:N_TOP_STATES]
        entropies = [compute_policy_entropy(Q, s, alpha) for s in top_states]
        mean_entropy = float(np.mean(entropies))

        alpha_str = f"{alpha:.1f}"
        np.save(f"results/q_table_alpha_{alpha_str}.npy", Q)

        print(f"alpha={alpha}: mean_reward(final100)={mean_reward_final100:.2f}  "
              f"mean_entropy(top{N_TOP_STATES})={mean_entropy:.4f}", flush=True)
        print(f"  top-10 states: {top_states.tolist()}", flush=True)
        print(f"  per-state entropies: {np.round(entropies, 4).tolist()}", flush=True)
        print(f"  states visited: {np.count_nonzero(visit_counts)}/{env.n_states}", flush=True)

        results.append({
            "alpha": alpha,
            "mean_reward": mean_reward_final100,
            "mean_entropy": mean_entropy,
        })

    alphas_arr = np.array([r["alpha"] for r in results])
    rewards_arr = np.array([r["mean_reward"] for r in results])
    entropies_arr = np.array([r["mean_entropy"] for r in results])
    np.savez("results/temperature_sweep_summary.npz",
             alphas=alphas_arr, mean_rewards=rewards_arr, mean_entropies=entropies_arr)

    print(f"\n{'=' * 70}\nSweep summary\n{'=' * 70}", flush=True)
    print(f"{'alpha':>8} {'mean_reward':>14} {'mean_entropy':>14}", flush=True)
    for r in results:
        print(f"{r['alpha']:>8.1f} {r['mean_reward']:>14.2f} {r['mean_entropy']:>14.4f}", flush=True)

    entropy_diffs = np.diff(entropies_arr)
    monotonic = bool(np.all(entropy_diffs >= -1e-6))
    print(f"\nSanity check: entropy monotonically non-decreasing with alpha: {monotonic}", flush=True)
    if not monotonic:
        print(f"  NOTE: entropy diffs between consecutive alphas: {np.round(entropy_diffs, 4).tolist()}",
              flush=True)

    return results


def recompute_entropy_at_fixed_states():
    """
    Post-hoc correction: recompute mean policy entropy at the SAME fixed
    10 reference states (FIXED_REFERENCE_STATES) for every alpha's already-
    saved Q-table, instead of each run's own (alpha-dependent) top-10
    most-visited states. No retraining -- loads results/q_table_alpha_*.npy.
    """
    results = []
    for alpha in ALPHAS:
        alpha_str = f"{alpha:.1f}"
        Q = np.load(f"results/q_table_alpha_{alpha_str}.npy")
        entropies = [compute_policy_entropy(Q, s, alpha) for s in FIXED_REFERENCE_STATES]
        mean_entropy = float(np.mean(entropies))
        results.append({"alpha": alpha, "mean_entropy": mean_entropy, "per_state": entropies})

        print(f"alpha={alpha}: mean_entropy(fixed 10 states)={mean_entropy:.4f}")
        print(f"  per-state entropies: {np.round(entropies, 4).tolist()}")

    entropies_arr = np.array([r["mean_entropy"] for r in results])
    entropy_diffs = np.diff(entropies_arr)
    monotonic = bool(np.all(entropy_diffs >= -1e-6))
    print(f"\nSanity check (fixed-state entropy): monotonically non-decreasing with alpha: {monotonic}")
    print(f"  entropy diffs between consecutive alphas: {np.round(entropy_diffs, 4).tolist()}")

    return results


if __name__ == "__main__":
    run_sweep()
