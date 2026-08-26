"""
Boltzmann verification for Part B.

For the 10 most-visited discrete states during training, compare the
theoretical Boltzmann policy softmax(Q[s]/alpha) against an empirical
action-frequency histogram obtained by directly forcing Pendulum-v1's
internal state (env.unwrapped.state = [theta, theta_dot]) to that state's
bin center and sampling from the trained stochastic policy 500 times.

Approach chosen: Pendulum-v1 doesn't support "reset to an exact discrete
state" via the public API, but its classic-control implementation exposes
a settable internal `state` attribute and a `_get_obs()` method (both
confirmed working directly beforehand). Setting state to the bin center and
reading back the obs -> discretize_obs round-trip is verified per-state
(mismatches are reported, not silently ignored) before treating the sampled
actions as belonging to that state.
"""

import numpy as np
import gymnasium as gym
from scipy.special import softmax
from scipy.stats import entropy, chisquare

from learning.pendulum_env import discretize_obs, N_ACTION_BINS, state_index_to_bin_centers

ALPHA = 0.5  # entropy temperature -- must match the value used during training
N_TOP_STATES = 10
N_SAMPLES = 500
CHI2_MIN_EXPECTED = 5  # standard rule-of-thumb validity threshold for chi-squared


def sample_empirical_action_distribution(env, Q, state_idx, alpha, n_samples, rng):
    theta_center, theta_dot_center = state_index_to_bin_centers(state_idx)
    action_counts = np.zeros(N_ACTION_BINS, dtype=int)
    mismatches = 0
    for _ in range(n_samples):
        env.unwrapped.state = np.array([theta_center, theta_dot_center])
        obs = env.unwrapped._get_obs()
        s_check = discretize_obs(obs)
        if s_check != state_idx:
            mismatches += 1
        probs = softmax(Q[s_check] / alpha)
        a = rng.choice(N_ACTION_BINS, p=probs)
        action_counts[a] += 1
    return action_counts, mismatches


def main():
    Q = np.load("results/q_table.npy")
    visit_counts = np.load("results/visit_counts.npy")

    top_states = np.argsort(visit_counts)[::-1][:N_TOP_STATES]

    print("=" * 78)
    print("Top 10 most-visited discrete states during training")
    print("=" * 78)
    for s in top_states:
        theta_c, theta_dot_c = state_index_to_bin_centers(s)
        print(f"  state={s:4d}  visits={visit_counts[s]:6d}  "
              f"theta_bin_center={theta_c:+.3f} rad  theta_dot_bin_center={theta_dot_c:+.3f} rad/s")

    env = gym.make("Pendulum-v1")
    env.reset(seed=0)
    rng = np.random.default_rng(123)

    print()
    print("=" * 78)
    print(f"Boltzmann verification: theoretical softmax(Q/alpha={ALPHA}) vs empirical (N={N_SAMPLES})")
    print("=" * 78)

    kl_divs = []
    chi2_stats = []
    chi2_pvalues = []

    for s in top_states:
        theoretical = softmax(Q[s] / ALPHA)
        action_counts, mismatches = sample_empirical_action_distribution(
            env, Q, s, ALPHA, N_SAMPLES, rng
        )
        empirical = action_counts / N_SAMPLES
        expected_counts = theoretical * N_SAMPLES

        theta_c, theta_dot_c = state_index_to_bin_centers(s)
        print(f"\nstate={s}  (theta={theta_c:+.3f}, theta_dot={theta_dot_c:+.3f})  visits={visit_counts[s]}")
        if mismatches > 0:
            print(f"  WARNING: {mismatches}/{N_SAMPLES} state-setting attempts discretized "
                  f"back to a DIFFERENT state index than intended -- results for this state "
                  f"may not cleanly represent state {s}.")

        print(f"  theoretical probs: {np.round(theoretical, 4)}")
        print(f"  empirical  probs : {np.round(empirical, 4)}")
        print(f"  empirical counts : {action_counts}")
        print(f"  expected counts (theoretical * {N_SAMPLES}): {np.round(expected_counts, 2)}")

        degenerate = np.any(expected_counts < CHI2_MIN_EXPECTED)
        if degenerate:
            print(f"  NOTE: chi-squared validity concern -- min expected count = "
                  f"{expected_counts.min():.3f} < {CHI2_MIN_EXPECTED} (standard rule-of-thumb "
                  f"threshold). The chi-squared approximation may be unreliable for this "
                  f"state; reporting the statistic anyway, not suppressing it.")

        zero_empirical_nonzero_theoretical = (empirical == 0) & (theoretical > 1e-6)
        if np.any(zero_empirical_nonzero_theoretical):
            print(f"  NOTE: action(s) {np.where(zero_empirical_nonzero_theoretical)[0].tolist()} "
                  f"had theoretical probability > 0 but ZERO empirical samples in {N_SAMPLES} "
                  f"draws -- KL divergence (theoretical||empirical) is mathematically infinite "
                  f"in this case; reporting as such below rather than smoothing it away.")

        with np.errstate(divide="ignore", invalid="ignore"):
            kl = entropy(theoretical, empirical)
        chi2_stat, p_value = chisquare(f_obs=action_counts, f_exp=expected_counts)

        kl_divs.append(kl)
        chi2_stats.append(chi2_stat)
        chi2_pvalues.append(p_value)

        print(f"  KL divergence (theoretical || empirical): {kl:.5f}")
        print(f"  chi-squared statistic: {chi2_stat:.4f}, p-value: {p_value:.4f}")

    env.close()

    finite_kl = [k for k in kl_divs if np.isfinite(k)]
    n_infinite_kl = len(kl_divs) - len(finite_kl)

    print()
    print("=" * 78)
    print("Averaged across all 10 states")
    print("=" * 78)
    if n_infinite_kl > 0:
        print(f"NOTE: {n_infinite_kl}/{N_TOP_STATES} states had infinite KL divergence "
              f"(zero empirical samples for a theoretically-possible action). Average KL "
              f"below is computed over the {len(finite_kl)} finite-KL states only -- an "
              f"average including inf would itself be inf and uninformative.")
    avg_kl = np.mean(finite_kl) if finite_kl else float("nan")
    print(f"Average KL divergence (finite states only, n={len(finite_kl)}): {avg_kl:.5f}")
    print(f"Average chi-squared statistic (all {N_TOP_STATES} states): {np.mean(chi2_stats):.4f}")
    print(f"Average p-value (all {N_TOP_STATES} states): {np.mean(chi2_pvalues):.4f}")
    print(f"States with p < 0.05 (reject null of matching distributions): "
          f"{int(np.sum(np.array(chi2_pvalues) < 0.05))}/{N_TOP_STATES}")


if __name__ == "__main__":
    main()
