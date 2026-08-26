"""
Tabular soft Q-learning (maximum-entropy RL) on the discretized Pendulum-v1.

Update rule (implemented exactly, per spec):
  Q(s,a) <- Q(s,a) + beta * [ r(s,a) + gamma*alpha*log( Sum_a' exp(Q(s',a')/alpha) ) - Q(s,a) ]

alpha = entropy temperature (fixed hyperparameter, NOT the learning rate).
beta  = learning rate, linearly decayed from beta_start to beta_end over the
        course of training (episode 0 -> beta_start, last episode -> beta_end).
        Linear decay chosen over exponential for simplicity; either is a
        reasonable default since none was mandated -- documented here.

scipy.special.logsumexp is used for the log(Sum exp(.)) term (not implemented
manually) because it handles overflow via the standard max-subtraction trick.
scipy.special.softmax is used for the Boltzmann action-sampling policy for
the same numerical-stability reason.
"""

import numpy as np
from scipy.special import logsumexp, softmax


def select_action(Q, s, alpha, rng):
    """Sample a ~ pi(a|s) = softmax(Q(s,.)/alpha) (the theoretical Boltzmann policy)."""
    probs = softmax(Q[s] / alpha)
    return int(rng.choice(len(probs), p=probs))


def soft_value(Q_s_next, alpha):
    """alpha * log( Sum_a' exp(Q(s',a')/alpha) ) -- the soft state value V(s')."""
    return alpha * logsumexp(Q_s_next / alpha)


def update_q(Q, s, a, r, s_next, alpha, gamma, beta):
    """One soft Q-learning update, in place."""
    target = r + gamma * soft_value(Q[s_next], alpha)
    Q[s, a] += beta * (target - Q[s, a])


def beta_schedule(episode, schedule_length=2000, beta_start=0.1, beta_end=0.01):
    """
    Linear decay of the learning rate beta from beta_start to beta_end over
    `schedule_length` episodes.

    IMPORTANT: schedule_length is fixed against the *intended full run*
    (2000 episodes by default), independent of how many episodes a given
    call to train() actually runs for. Previously this decayed relative to
    train()'s own n_episodes argument, which meant a short 300-episode test
    run and the full 2000-episode run used completely different beta
    trajectories at the same episode number -- a real bug that made
    intermediate checks non-representative of the full run. episode is
    clipped to schedule_length so episodes beyond it just hold at beta_end.
    """
    frac = min(episode / max(schedule_length - 1, 1), 1.0)
    return beta_start + frac * (beta_end - beta_start)


def check_plateau(reward_history, window=100, threshold=0.02):
    """
    Plateau := relative improvement of the most recent `window`-episode
    rolling-mean reward over the previous `window`-episode window is below
    `threshold`. Rewards here are typically negative (Pendulum cost-like
    reward), so "improvement" means becoming less negative (higher).
    Requires >= 2*window episodes of history; returns (False, None) otherwise.
    """
    if len(reward_history) < 2 * window:
        return False, None
    recent = np.mean(reward_history[-window:])
    previous = np.mean(reward_history[-2 * window:-window])
    denom = abs(previous) + 1e-8
    rel_improvement = (recent - previous) / denom
    return (rel_improvement < threshold), rel_improvement


def train(env, n_episodes=2000, max_steps=200, alpha=0.5, gamma=0.98,
          beta_start=0.1, beta_end=0.01, beta_schedule_length=2000, seed=None,
          check_plateau_from=200, verbose_every=None):
    """
    Train tabular soft Q-learning on env, an object exposing:
      .n_states, .n_actions
      .reset(seed=None) -> (state_idx, info)
      .step(action_idx) -> (next_state_idx, reward, terminated, truncated, info)

    Only the very first episode's reset is seeded (if `seed` is given); later
    episodes reset with seed=None so they draw fresh starting states from the
    environment's own (already-seeded, so still reproducible for a given
    master seed) internal RNG stream, rather than restarting from an
    identical state every episode.

    beta_schedule_length: the episode count the beta decay is defined
    against (default 2000, the intended full run length), NOT n_episodes.
    This means a short test run (e.g. n_episodes=300) and the full run
    (n_episodes=2000) use the identical beta trajectory at any given
    episode number, so intermediate checks are representative of the full
    run. Set beta_schedule_length == n_episodes explicitly if a self-
    contained decay-over-this-exact-run is actually what's wanted.

    Returns:
      Q: (n_states, n_actions) trained soft Q-table
      reward_history: list of total reward per episode
      visit_counts: (n_states,) array, how many times each discrete state
        was visited (start-of-episode + all transitions) -- used in Step 4
        to identify the most-visited states.
      plateau_info: {"plateaued": bool, "episode": int or None}
      beta_history: list of the beta value used in each episode (for
        diagnostics / regression testing of the schedule).
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    visit_counts = np.zeros(env.n_states, dtype=np.int64)
    reward_history = []
    beta_history = []
    plateau_info = {"plateaued": False, "episode": None}

    for ep in range(n_episodes):
        beta = beta_schedule(ep, beta_schedule_length, beta_start, beta_end)
        beta_history.append(beta)
        s, _ = env.reset(seed=seed if ep == 0 else None)
        visit_counts[s] += 1
        ep_reward = 0.0

        for t in range(max_steps):
            a = select_action(Q, s, alpha, rng)
            s_next, r, terminated, truncated, _ = env.step(a)
            update_q(Q, s, a, r, s_next, alpha, gamma, beta)
            visit_counts[s_next] += 1
            ep_reward += r
            s = s_next
            if terminated or truncated:
                break

        reward_history.append(ep_reward)

        if ep >= check_plateau_from and not plateau_info["plateaued"]:
            plateaued, _ = check_plateau(reward_history)
            if plateaued:
                plateau_info["plateaued"] = True
                plateau_info["episode"] = ep

        if verbose_every and (ep + 1) % verbose_every == 0:
            window = reward_history[-100:] if len(reward_history) >= 100 else reward_history
            print(f"Episode {ep + 1}/{n_episodes}  rolling_mean_reward(last {len(window)})={np.mean(window):.2f}")

    return Q, reward_history, visit_counts, plateau_info, beta_history
