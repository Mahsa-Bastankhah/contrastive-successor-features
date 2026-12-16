"""Sliding windows of (position, action) pairs for the CSF encoder."""
import numpy as np


def sa_windows(obs, actions, hist_len):
    """Windows ending at each time, oldest slot first.

    Slot ``k`` is ``concat(s_k, a_k)``, the position and the action taken
    there. Times before the episode start are ``(s_0, 0)``.

    Args:
        obs: array (T, obs_dim)
        actions: array (T, action_dim), action taken at each obs
        hist_len: number of slots, including the current one

    Returns:
        array (T, hist_len * (obs_dim + action_dim))
    """
    obs = np.asarray(obs, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if obs.ndim != 2 or actions.ndim != 2:
        raise ValueError('obs and actions must be rank-2.')
    if len(obs) != len(actions):
        raise ValueError('obs and actions must have the same length.')
    if hist_len < 1:
        raise ValueError('hist_len must be at least 1.')
    if len(obs) == 0:
        raise ValueError('obs must be non-empty.')

    feat = np.concatenate([obs, actions], axis=1)
    if hist_len == 1:
        return feat
    pad = np.zeros((hist_len - 1, feat.shape[1]), dtype=np.float32)
    pad[:, :obs.shape[1]] = obs[0]
    seq = np.concatenate([pad, feat], axis=0)
    # seq[t : t + hist_len] is the window ending at time t.
    windows = np.lib.stride_tricks.sliding_window_view(seq, hist_len, axis=0)
    # (T, feat, hist_len) -> (T, hist_len, feat), oldest first.
    windows = np.moveaxis(windows, -1, 1)
    return np.ascontiguousarray(windows.reshape(len(obs), -1))


def policy_window(past_obs, past_actions, current_obs, hist_len, action_dim):
    """History the policy sees before it chooses the current action.

    Same layout as :func:`sa_windows`: ``hist_len`` slots of
    ``concat(position, action)``, oldest first. The newest slot is the
    current position with a zero action, because that action is not known yet.
    Earlier missing slots repeat the oldest position with a zero action.
    """
    current_obs = np.asarray(current_obs, dtype=np.float32).reshape(-1)
    obs_dim = int(current_obs.size)
    action_dim = int(action_dim)
    if hist_len < 1:
        raise ValueError('hist_len must be at least 1.')
    feat = obs_dim + action_dim
    slots = np.zeros((hist_len, feat), dtype=np.float32)
    n_past = min(hist_len - 1, len(past_obs), len(past_actions))
    n_pad = hist_len - 1 - n_past
    pad_obs = np.asarray(past_obs[0], dtype=np.float32).reshape(-1) if n_past else current_obs
    for j in range(n_pad):
        slots[j, :obs_dim] = pad_obs
    start = len(past_obs) - n_past
    for k in range(n_past):
        slots[n_pad + k, :obs_dim] = np.asarray(past_obs[start + k], dtype=np.float32).reshape(-1)
        slots[n_pad + k, obs_dim:] = np.asarray(past_actions[start + k], dtype=np.float32).reshape(-1)
    slots[-1, :obs_dim] = current_obs
    return slots.reshape(-1)


def zero_latest_action(windows, hist_len, obs_dim, action_dim):
    """Copy windows and set the newest action slot to zero."""
    windows = np.array(windows, copy=True)
    feat = int(obs_dim) + int(action_dim)
    action_start = (int(hist_len) - 1) * feat + int(obs_dim)
    windows[..., action_start:action_start + int(action_dim)] = 0
    return windows
