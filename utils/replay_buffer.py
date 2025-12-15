"""
Replay Buffers for DQN Training

Implements:
- Standard Replay Buffer
- Prioritized Experience Replay (PER) with Sum Tree
- N-step returns support
"""

import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
import torch


@dataclass
class Transition:
    """A single transition in the replay buffer."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class SumTree:
    """
    Sum Tree data structure for efficient prioritized sampling.

    Each leaf node contains a priority value, and parent nodes contain
    the sum of their children. This allows O(log n) sampling and updating.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write_idx = 0
        self.n_entries = 0

    def _propagate(self, idx: int, change: float):
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        """Find the leaf node for a given cumulative sum."""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    @property
    def total(self) -> float:
        """Total sum of all priorities."""
        return self.tree[0]

    def add(self, priority: float, data: object):
        """Add a new experience with given priority."""
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(idx, priority)

        self.write_idx = (self.write_idx + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float):
        """Update priority of a leaf node."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float) -> Tuple[int, float, object]:
        """
        Get leaf node for a given cumulative sum.

        Returns:
            (tree_idx, priority, data)
        """
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    @property
    def min_priority(self) -> float:
        """Minimum priority in the tree (excluding zeros)."""
        leaf_nodes = self.tree[self.capacity - 1:self.capacity - 1 + self.n_entries]
        return np.min(leaf_nodes[leaf_nodes > 0]) if np.any(leaf_nodes > 0) else 1.0

    @property
    def max_priority(self) -> float:
        """Maximum priority in the tree."""
        return np.max(self.tree[self.capacity - 1:self.capacity - 1 + self.n_entries])


class ReplayBuffer:
    """
    Standard Experience Replay Buffer.

    Stores transitions and samples uniformly at random.
    """

    def __init__(self, capacity: int, state_shape: Tuple[int, ...]):
        self.capacity = capacity
        self.state_shape = state_shape
        self.position = 0
        self.size = 0

        # Pre-allocate memory
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add a transition to the buffer."""
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions."""
        indices = np.random.choice(self.size, batch_size, replace=False)

        return {
            "states": torch.FloatTensor(self.states[indices]),
            "actions": torch.LongTensor(self.actions[indices]),
            "rewards": torch.FloatTensor(self.rewards[indices]),
            "next_states": torch.FloatTensor(self.next_states[indices]),
            "dones": torch.FloatTensor(self.dones[indices]),
            "indices": indices,
            "weights": torch.ones(batch_size),  # Uniform weights
        }

    def __len__(self) -> int:
        return self.size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer.

    Samples transitions based on their TD-error priority, allowing
    the agent to learn more efficiently from surprising transitions.

    Paper: "Prioritized Experience Replay" (Schaul et al., 2015)

    Args:
        capacity: Maximum number of transitions to store
        state_shape: Shape of state observations
        alpha: Priority exponent (0 = uniform, 1 = full prioritization)
        beta_start: Initial importance sampling weight
        beta_frames: Number of frames to anneal beta to 1.0
    """

    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
    ):
        self.capacity = capacity
        self.state_shape = state_shape
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1

        # Sum tree for efficient prioritized sampling
        self.tree = SumTree(capacity)

        # Data storage
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.position = 0
        self.size = 0
        self.max_priority = 1.0

    @property
    def beta(self) -> float:
        """Current beta value for importance sampling."""
        return min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add a transition with maximum priority."""
        # Store data
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)

        # Add to sum tree with max priority
        self.tree.add(self.max_priority ** self.alpha, self.position)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions based on priority."""
        indices = []
        tree_indices = []
        priorities = []

        # Segment the total priority range
        segment = self.tree.total / batch_size

        for i in range(batch_size):
            # Sample from each segment
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)

            tree_idx, priority, data_idx = self.tree.get(s)
            indices.append(data_idx)
            tree_indices.append(tree_idx)
            priorities.append(priority)

        indices = np.array(indices)
        priorities = np.array(priorities)

        # Compute importance sampling weights
        probs = priorities / self.tree.total
        weights = (self.size * probs) ** (-self.beta)
        weights /= weights.max()  # Normalize

        self.frame += 1

        return {
            "states": torch.FloatTensor(self.states[indices]),
            "actions": torch.LongTensor(self.actions[indices]),
            "rewards": torch.FloatTensor(self.rewards[indices]),
            "next_states": torch.FloatTensor(self.next_states[indices]),
            "dones": torch.FloatTensor(self.dones[indices]),
            "indices": np.array(tree_indices),
            "weights": torch.FloatTensor(weights),
        }

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + 1e-5) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return self.size


class NStepReplayBuffer:
    """
    N-step Replay Buffer for multi-step returns.

    Computes n-step returns for more efficient credit assignment.
    Can be combined with prioritized replay.

    Args:
        capacity: Maximum buffer size
        state_shape: Shape of observations
        n_step: Number of steps for n-step returns
        gamma: Discount factor
        use_per: Whether to use prioritized replay
    """

    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        n_step: int = 3,
        gamma: float = 0.99,
        use_per: bool = True,
        alpha: float = 0.6,
        beta_start: float = 0.4,
    ):
        self.n_step = n_step
        self.gamma = gamma

        # N-step transition buffer
        self.n_step_buffer: List[Tuple] = []

        # Main buffer
        if use_per:
            self.buffer = PrioritizedReplayBuffer(
                capacity, state_shape, alpha=alpha, beta_start=beta_start
            )
        else:
            self.buffer = ReplayBuffer(capacity, state_shape)

        self.use_per = use_per

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add transition to n-step buffer and possibly to main buffer."""
        self.n_step_buffer.append((state, action, reward, next_state, done))

        # If we have enough transitions, compute n-step return
        if len(self.n_step_buffer) >= self.n_step:
            n_step_return = 0.0
            for i in range(self.n_step):
                n_step_return += (self.gamma ** i) * self.n_step_buffer[i][2]

            # Get first state and action, last next_state
            state = self.n_step_buffer[0][0]
            action = self.n_step_buffer[0][1]
            next_state = self.n_step_buffer[-1][3]
            done = self.n_step_buffer[-1][4]

            self.buffer.push(state, action, n_step_return, next_state, done)
            self.n_step_buffer.pop(0)

        # If episode ended, flush remaining transitions
        if done:
            while len(self.n_step_buffer) > 0:
                n_step_return = 0.0
                for i, transition in enumerate(self.n_step_buffer):
                    n_step_return += (self.gamma ** i) * transition[2]

                state = self.n_step_buffer[0][0]
                action = self.n_step_buffer[0][1]
                next_state = self.n_step_buffer[-1][3]

                self.buffer.push(state, action, n_step_return, next_state, True)
                self.n_step_buffer.pop(0)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample from the main buffer."""
        return self.buffer.sample(batch_size)

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities if using PER."""
        if self.use_per:
            self.buffer.update_priorities(indices, td_errors)

    def __len__(self) -> int:
        return len(self.buffer)
