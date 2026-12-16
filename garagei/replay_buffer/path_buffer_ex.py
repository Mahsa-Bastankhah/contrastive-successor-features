"""A replay buffer that efficiently stores and can sample whole paths."""
import collections

import numpy as np


class PathBufferEx:
    """A replay buffer that stores and can sample whole paths.

    This buffer only stores valid steps, and doesn't require paths to
    have a maximum length.

    Args:
        capacity_in_transitions (int): Total memory allocated for the buffer.

    """

    def __init__(self, capacity_in_transitions, pixel_shape, sample_goals: bool = False, discount: float = 0.99):
        self._capacity = capacity_in_transitions
        self._transitions_stored = 0
        self._first_idx_of_next_path = 0
        # Each path in the buffer has a tuple of two ranges in
        # self._path_segments. If the path is stored in a single contiguous
        # region of the buffer, the second range will be range(0, 0).
        # The "left" side of the deque contains the oldest path.
        self._path_segments = collections.deque()
        self._buffer = {}

        if pixel_shape is not None:
            self._pixel_dim = np.prod(pixel_shape)
        else:
            self._pixel_dim = None
        self._pixel_keys = ['obs', 'next_obs']

        self.sample_goals = sample_goals
        self.discount = discount
        self.sa_history_len = 1
        self.idx_to_horizon = { i: (self._capacity - 1) for i in range(self._capacity) }
        self.idx_to_start = { i: 0 for i in range(self._capacity) }
        # Previous buffer index on the same path, and a per-path id so a walk
        # stops at an overwritten slot instead of crossing episodes.
        self._idx_to_prev = np.full(self._capacity, -1, dtype=np.int64)
        self._idx_to_gen = np.full(self._capacity, -1, dtype=np.int64)
        self._path_gen = 0

    def _path_indices(self, first_seg, second_seg):
        """Ordered buffer indices for one path (handles wrap-around)."""
        idxs = list(range(first_seg.start, first_seg.stop))
        if second_seg.stop != 0:
            idxs.extend(range(second_seg.start, second_seg.stop))
        return idxs

    def add_path(self, path):
        """Add a path to the buffer.

        Args:
            path (dict): A dict of array of shape (path_len, flat_dim).

        Raises:
            ValueError: If a key is missing from path or path has wrong shape.

        """
        path_len = self._get_path_length(path)
        first_seg, second_seg = self._next_path_segments(path_len)
        # Remove paths which will overlap with this one.
        while (self._path_segments and self._segments_overlap(
                first_seg, self._path_segments[0][0])):
            self._path_segments.popleft()
        while (self._path_segments and self._segments_overlap(
                second_seg, self._path_segments[0][0])):
            self._path_segments.popleft()
        self._path_segments.append((first_seg, second_seg))
        path_idxs = self._path_indices(first_seg, second_seg)
        path_start = path_idxs[0]
        path_horizon = path_idxs[-1]
        path_gen = self._path_gen
        self._path_gen += 1
        prev = -1
        for buf_i in path_idxs:
            self._idx_to_prev[buf_i] = prev
            self._idx_to_gen[buf_i] = path_gen
            prev = buf_i
        for key, array in path.items():
            if self._pixel_dim is not None and key in self._pixel_keys:
                pixel_key = f'{key}_pixel'
                state_key = f'{key}_state'
                if pixel_key not in self._buffer:
                    self._buffer[pixel_key] = np.random.randint(0, 255, (self._capacity, self._pixel_dim), dtype=np.uint8)  # For memory preallocation
                    self._buffer[state_key] = np.zeros((self._capacity, array.shape[1] - self._pixel_dim), dtype=array.dtype)
                self._buffer[pixel_key][first_seg.start:first_seg.stop] = array[:len(first_seg), :self._pixel_dim]
                self._buffer[state_key][first_seg.start:first_seg.stop] = array[:len(first_seg), self._pixel_dim:]
                self._buffer[pixel_key][second_seg.start:second_seg.stop] = array[len(first_seg):, :self._pixel_dim]
                self._buffer[state_key][second_seg.start:second_seg.stop] = array[len(first_seg):, self._pixel_dim:]
            else:
                buf_arr = self._get_or_allocate_key(key, array)
                buf_arr[first_seg.start:first_seg.stop] = array[:len(first_seg)]
                buf_arr[second_seg.start:second_seg.stop] = array[len(first_seg):]

        for i in path_idxs:
            self.idx_to_start[i] = path_start
            self.idx_to_horizon[i] = path_horizon

        if second_seg.stop != 0:
            self._first_idx_of_next_path = second_seg.stop
        else:
            self._first_idx_of_next_path = first_seg.stop
        self._transitions_stored = min(self._capacity,
                                       self._transitions_stored + path_len)

    def sample_transitions(self, batch_size: int):
        """Sample a batch of transitions from the buffer.

        Args:
            batch_size (int): Number of transitions to sample.

        Returns:
            dict: A dict of arrays of shape (batch_size, flat_dim).

        """
        idx = np.random.choice(self._transitions_stored, batch_size)
        if self._pixel_dim is not None:
            ret_dict = {}
            keys = set(self._buffer.keys())
            for key in self._pixel_keys:
                pixel_key = f'{key}_pixel'
                state_key = f'{key}_state'
                keys.remove(pixel_key)
                keys.remove(state_key)
                if self._buffer[state_key].shape[1] != 0:
                    ret_dict[key] = np.concatenate([self._buffer[pixel_key][idx], self._buffer[state_key][idx]], axis=1)
                else:
                    ret_dict[key] = self._buffer[pixel_key][idx]
            for key in keys:
                ret_dict[key] = self._buffer[key][idx]
            return self._maybe_attach_sa_history(ret_dict, idx)
        else:
            # TODO: we currently don't consider the case where there is two segments
            # TODO: we currently ignore the next obs, which means we might miss s_T
            if self.sample_goals:
                horizons = [self.idx_to_horizon[i] for i in idx]

                future_goals = []
                future_goals_prev = []
                # future_coords = []
                for start, horizon in zip(idx, horizons):
                    pos = np.arange(horizon - start)

                    if horizon == start:
                        future_goals.append(self._buffer['next_obs'][horizon])
                        future_goals_prev.append(self._buffer['next_obs'][horizon - 1])
                        # future_coords.append(self._buffer['next_coordinates'][horizon])
                        continue
                    
                    probs = self.discount ** pos
                    probs /= probs.sum()

                    f_idx = np.random.choice(pos, size=1, p=probs).item() + 1
                    assert start + f_idx <= horizon, 'sampled idx should not exceed horizon!'
                    future_goals.append(self._buffer['obs'][start + f_idx])
                    future_goals_prev.append(self._buffer['obs'][start + f_idx - 1])
                    # future_coords.append(self._buffer['coordinates'][start + f_idx])
                future_goals = np.stack(future_goals, axis=0)
                future_goals_prev = np.stack(future_goals_prev, axis=0)
                # future_coords = np.stack(future_coords, axis=0)

                results = {key: buf_arr[idx] for key, buf_arr in self._buffer.items()}
                results['future_obs'] = future_goals
                results['future_obs_prev'] = future_goals_prev
                # results['future_coordinates'] = future_coords

                return self._maybe_attach_sa_history(results, idx)

            results = {key: buf_arr[idx] for key, buf_arr in self._buffer.items()}
            return self._maybe_attach_sa_history(results, idx)

    def sample_geo_from_s0(self, batch_size: int):
        """Uniformly sample trajectories; return (s0, geometrically-sampled s_T, z).

        Each path is equally likely. For a path of length L, sample offset
        t in {1, ..., L-1} (or the terminal next_obs when L==1) with
        P(t) ∝ γ^{t-1}. Returns the path's initial obs, that future obs, and
        the skill z stored on the path.
        """
        if not self._path_segments:
            raise ValueError('No paths stored in buffer.')
        if 'obs' not in self._buffer:
            raise ValueError('Buffer has no obs key.')

        path_list = list(self._path_segments)
        chosen = np.random.randint(0, len(path_list), size=batch_size)

        initial_obs = []
        future_obs = []
        options = []
        has_options = 'options' in self._buffer

        for p_idx in chosen:
            first_seg, second_seg = path_list[p_idx]
            idxs = self._path_indices(first_seg, second_seg)
            s0 = self._buffer['obs'][idxs[0]]
            initial_obs.append(s0)

            if has_options:
                options.append(self._buffer['options'][idxs[0]])

            if len(idxs) == 1:
                # Single-step path: use next_obs at that index as s_T.
                if 'next_obs' in self._buffer:
                    future_obs.append(self._buffer['next_obs'][idxs[0]])
                else:
                    future_obs.append(s0)
                continue

            # Offsets 1..L-1 along the path (exclude s0 itself).
            offsets = np.arange(1, len(idxs))
            probs = self.discount ** (offsets - 1).astype(np.float64)
            probs /= probs.sum()
            t = int(np.random.choice(offsets, p=probs))
            future_obs.append(self._buffer['obs'][idxs[t]])

        results = {
            'initial_obs': np.stack(initial_obs, axis=0),
            'future_obs': np.stack(future_obs, axis=0),
        }
        if has_options:
            results['options'] = np.stack(options, axis=0)
        return results

    def sample_geo_from_s(self, batch_size: int):
        """Uniform traj, uniform s on traj, then s_f geometrically ahead of s.

        Returns (s, s_f, z) as initial_obs / future_obs / options so the TE
        path can reuse the same keys as sample_geo_from_s0.
        Truncated geometric over remaining steps: P(Δ) ∝ γ^{Δ-1}, Δ≥1.
        """
        if not self._path_segments:
            raise ValueError('No paths stored in buffer.')
        if 'obs' not in self._buffer:
            raise ValueError('Buffer has no obs key.')

        path_list = list(self._path_segments)
        chosen = np.random.randint(0, len(path_list), size=batch_size)

        anchor_obs = []
        future_obs = []
        options = []
        has_options = 'options' in self._buffer

        for p_idx in chosen:
            first_seg, second_seg = path_list[p_idx]
            idxs = self._path_indices(first_seg, second_seg)
            L = len(idxs)

            if has_options:
                options.append(self._buffer['options'][idxs[0]])

            if L == 1:
                s = self._buffer['obs'][idxs[0]]
                anchor_obs.append(s)
                if 'next_obs' in self._buffer:
                    future_obs.append(self._buffer['next_obs'][idxs[0]])
                else:
                    future_obs.append(s)
                continue

            # Uniform anchor s among indices that still have at least one future step.
            # Prefer sampling among 0..L-2 so we can always take a future; if somehow
            # only the last index remains, fall back to next_obs.
            s_pos = int(np.random.randint(0, L - 1))
            anchor_obs.append(self._buffer['obs'][idxs[s_pos]])

            # Remaining offsets Δ = 1..L-1-s_pos along the path
            max_delta = L - 1 - s_pos
            deltas = np.arange(1, max_delta + 1)
            probs = self.discount ** (deltas - 1).astype(np.float64)
            probs /= probs.sum()
            delta = int(np.random.choice(deltas, p=probs))
            future_obs.append(self._buffer['obs'][idxs[s_pos + delta]])

        results = {
            'initial_obs': np.stack(anchor_obs, axis=0),
            'future_obs': np.stack(future_obs, axis=0),
        }
        if has_options:
            results['options'] = np.stack(options, axis=0)
        return results

    def iter_paths(self, keys):
        """Yield one dict of arrays per stored path, in path order.

        Wrapped paths are stitched back into a single time axis. A path is
        skipped when any requested key is missing.
        """
        for first_seg, second_seg in self._path_segments:
            idxs = self._path_indices(first_seg, second_seg)
            if any(key not in self._buffer for key in keys):
                return
            yield {key: self._buffer[key][idxs] for key in keys}

    def _history_chain(self, index, length):
        """Buffer indices from oldest to ``index``, staying on one path."""
        chain = [int(index)]
        cur = int(index)
        gen = int(self._idx_to_gen[cur])
        while len(chain) < length:
            prev = int(self._idx_to_prev[cur])
            if prev < 0 or int(self._idx_to_gen[prev]) != gen:
                break
            chain.append(prev)
            cur = prev
        chain.reverse()
        return chain

    def _pack_sa_chain(self, chain, hist_len):
        """One window: ``hist_len`` slots of concat(position, action).

        Missing early slots repeat the oldest stored position with a zero action.
        """
        obs = self._buffer['obs']
        acts = self._buffer['actions']
        obs_dim = obs.shape[1]
        feat_dim = obs_dim + acts.shape[1]
        slots = np.zeros((hist_len, feat_dim), dtype=np.float32)
        pad_obs = np.asarray(obs[chain[0]], dtype=np.float32)
        n_pad = hist_len - len(chain)
        for j in range(n_pad):
            slots[j, :obs_dim] = pad_obs
        for k, buf_i in enumerate(chain):
            slots[n_pad + k, :obs_dim] = obs[buf_i]
            slots[n_pad + k, obs_dim:] = acts[buf_i]
        return slots

    def _sa_history_batch(self, idx, hist_len):
        """Current and next (state, action) windows for sampled transitions.

        Current window ends at ``(s_t, a_t)``. Next window is that window
        shifted by one step, ending at ``(s_{t+1}, a_{t+1})``.
        """
        if 'actions' not in self._buffer or 'next_obs' not in self._buffer or 'next_actions' not in self._buffer:
            raise ValueError('sa history requires obs, actions, next_obs, and next_actions in the buffer.')
        obs_dim = self._buffer['obs'].shape[1]
        feat_dim = obs_dim + self._buffer['actions'].shape[1]
        cur = np.empty((len(idx), hist_len * feat_dim), dtype=np.float32)
        nxt = np.empty((len(idx), hist_len * feat_dim), dtype=np.float32)
        next_obs = self._buffer['next_obs']
        next_acts = self._buffer['next_actions']
        for b, i in enumerate(idx):
            slots = self._pack_sa_chain(self._history_chain(int(i), hist_len), hist_len)
            cur[b] = slots.reshape(-1)
            new_slot = np.concatenate([
                np.asarray(next_obs[int(i)], dtype=np.float32),
                np.asarray(next_acts[int(i)], dtype=np.float32),
            ])
            nxt_slots = np.concatenate([slots[1:], new_slot[None]], axis=0)
            nxt[b] = nxt_slots.reshape(-1)
        return cur, nxt

    def _maybe_attach_sa_history(self, results, idx):
        hist_len = int(getattr(self, 'sa_history_len', 1) or 1)
        if hist_len <= 1:
            return results
        if self._pixel_dim is not None:
            raise ValueError('sa history is not supported with pixel observations.')
        phi_obs, phi_next = self._sa_history_batch(idx, hist_len)
        results['phi_obs'] = phi_obs
        results['phi_next_obs'] = phi_next
        # Policy input is the same window with the not-yet-chosen action blanked.
        from iod.sa_history import zero_latest_action
        obs_dim = self._buffer['obs'].shape[1]
        action_dim = self._buffer['actions'].shape[1]
        results['policy_obs'] = zero_latest_action(phi_obs, hist_len, obs_dim, action_dim)
        results['policy_next_obs'] = zero_latest_action(phi_next, hist_len, obs_dim, action_dim)
        return results

    def _next_path_segments(self, n_indices):
        """Compute where the next path should be stored.

        Args:
            n_indices (int): Path length.

        Returns:
            tuple: Lists of indices where path should be stored.

        Raises:
            ValueError: If path length is greater than the size of buffer.

        """
        if n_indices > self._capacity:
            raise ValueError('Path is too long to store in buffer.')
        start = self._first_idx_of_next_path
        end = start + n_indices
        if end > self._capacity:
            second_end = end - self._capacity
            return (range(start, self._capacity), range(0, second_end))
        else:
            return (range(start, end), range(0, 0))

    def _get_or_allocate_key(self, key, array):
        """Get or allocate key in the buffer.

        Args:
            key (str): Key in buffer.
            array (numpy.ndarray): Array corresponding to key.

        Returns:
            numpy.ndarray: A NumPy array corresponding to key in the buffer.

        """
        buf_arr = self._buffer.get(key, None)
        if buf_arr is None:
            buf_arr = np.zeros((self._capacity, array.shape[1]), array.dtype)
            self._buffer[key] = buf_arr
        return buf_arr

    def clear(self):
        """Clear buffer."""
        self._transitions_stored = 0
        self._first_idx_of_next_path = 0
        self._path_segments.clear()
        self._buffer.clear()
        self._idx_to_prev[:] = -1
        self._idx_to_gen[:] = -1
        self._path_gen = 0

    @staticmethod
    def _get_path_length(path):
        """Get path length.

        Args:
            path (dict): Path.

        Returns:
            length: Path length.

        Raises:
            ValueError: If path is empty or has inconsistent lengths.

        """
        length_key = None
        length = None
        for key, value in path.items():
            if length is None:
                length = len(value)
                length_key = key
            elif len(value) != length:
                raise ValueError('path has inconsistent lengths between '
                                 '{!r} and {!r}.'.format(length_key, key))
        if not length:
            raise ValueError('Nothing in path')
        return length

    @staticmethod
    def _segments_overlap(seg_a, seg_b):
        """Compute if two segments overlap.

        Args:
            seg_a (range): List of indices of the first segment.
            seg_b (range): List of indices of the second segment.

        Returns:
            bool: True iff the input ranges overlap at at least one index.

        """
        # Empty segments never overlap.
        if not seg_a or not seg_b:
            return False
        first = seg_a
        second = seg_b
        if seg_b.start < seg_a.start:
            first, second = seg_b, seg_a
        assert first.start <= second.start
        return first.stop > second.start

    @property
    def n_transitions_stored(self):
        """Return the size of the replay buffer.

        Returns:
            int: Size of the current replay buffer.

        """
        return int(self._transitions_stored)
