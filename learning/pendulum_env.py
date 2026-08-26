"""
Discretized wrapper around Gymnasium's Pendulum-v1 for tabular soft Q-learning.

Action space: continuous torque in [-2, 2] -> 7 evenly spaced discrete values.
Observation space: (cos theta, sin theta, theta_dot) -> (theta, theta_dot) via
atan2, then binned into 24x24 = 576 discrete states.
"""

import numpy as np
import gymnasium as gym

N_ACTION_BINS = 7
N_THETA_BINS = 24
N_THETA_DOT_BINS = 24
N_STATES = N_THETA_BINS * N_THETA_DOT_BINS  # 576

THETA_DOT_RANGE = 8.0  # Pendulum-v1 angular velocity range: [-8, 8]

# 7 evenly spaced torques in [-2, 2]
ACTION_VALUES = np.linspace(-2.0, 2.0, N_ACTION_BINS)

# Bin edges: 24 bins over [-pi, pi] and [-8, 8]
THETA_EDGES = np.linspace(-np.pi, np.pi, N_THETA_BINS + 1)
THETA_DOT_EDGES = np.linspace(-THETA_DOT_RANGE, THETA_DOT_RANGE, N_THETA_DOT_BINS + 1)


def action_index_to_torque(action_idx):
    """Map a discrete action index (0..6) to its continuous torque value."""
    return ACTION_VALUES[action_idx]


def discretize_obs(obs):
    """
    Convert raw Pendulum-v1 observation (cos theta, sin theta, theta_dot)
    into a single discrete state index in [0, 575].
    """
    cos_theta, sin_theta, theta_dot = obs
    theta = np.arctan2(sin_theta, cos_theta)  # in [-pi, pi]

    # clip guards against theta_dot slightly outside [-8,8] (shouldn't happen
    # per the space definition, but np.digitize would otherwise put it in an
    # out-of-range bin index) and theta at exactly +pi from float rounding.
    theta_clipped = np.clip(theta, -np.pi, np.pi - 1e-9)
    theta_dot_clipped = np.clip(theta_dot, -THETA_DOT_RANGE, THETA_DOT_RANGE - 1e-9)

    theta_bin = np.digitize(theta_clipped, THETA_EDGES) - 1
    theta_dot_bin = np.digitize(theta_dot_clipped, THETA_DOT_EDGES) - 1

    theta_bin = int(np.clip(theta_bin, 0, N_THETA_BINS - 1))
    theta_dot_bin = int(np.clip(theta_dot_bin, 0, N_THETA_DOT_BINS - 1))

    return theta_bin * N_THETA_DOT_BINS + theta_dot_bin


def state_index_to_bin_centers(state_idx):
    """Inverse-ish helper: approximate (theta, theta_dot) bin centers for a state index."""
    theta_bin = state_idx // N_THETA_DOT_BINS
    theta_dot_bin = state_idx % N_THETA_DOT_BINS
    theta_center = (THETA_EDGES[theta_bin] + THETA_EDGES[theta_bin + 1]) / 2
    theta_dot_center = (THETA_DOT_EDGES[theta_dot_bin] + THETA_DOT_EDGES[theta_dot_bin + 1]) / 2
    return theta_center, theta_dot_center


class DiscretePendulumEnv:
    """Thin wrapper: discrete action index in, discrete state index out."""

    def __init__(self, render_mode=None):
        self.env = gym.make("Pendulum-v1", render_mode=render_mode)
        self.n_states = N_STATES
        self.n_actions = N_ACTION_BINS

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return discretize_obs(obs), info

    def step(self, action_idx):
        torque = action_index_to_torque(action_idx)
        obs, reward, terminated, truncated, info = self.env.step(np.array([torque], dtype=np.float32))
        return discretize_obs(obs), reward, terminated, truncated, info

    def close(self):
        self.env.close()
