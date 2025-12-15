"""
2048 Game Environment for Reinforcement Learning
Implements a Gymnasium-compatible environment with optimized game logic.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional, Dict, Any


class Game2048Env(gym.Env):
    """
    2048 Game Environment

    State Representation:
        - 4x4 grid with log2 encoded values (0 = empty, 1 = 2, 2 = 4, ..., 17 = 131072)
        - Supports multiple observation modes: 'raw', 'onehot', 'log2'

    Actions:
        - 0: Up, 1: Right, 2: Down, 3: Left

    Rewards:
        - Score gained from merging tiles
        - Optional shaping rewards for strategic play
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"]}

    # Action mappings
    UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
    ACTION_NAMES = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        obs_mode: str = "log2",  # 'raw', 'onehot', 'log2'
        reward_mode: str = "score",  # 'score', 'shaped', 'log_score'
        max_tile: int = 17,  # Maximum tile exponent (17 = 2^17 = 131072)
    ):
        super().__init__()

        self.render_mode = render_mode
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.max_tile = max_tile
        self.size = 4

        # Action space: 4 directions
        self.action_space = spaces.Discrete(4)

        # Observation space depends on mode
        if obs_mode == "raw":
            self.observation_space = spaces.Box(
                low=0, high=2**max_tile, shape=(4, 4), dtype=np.float32
            )
        elif obs_mode == "onehot":
            # One-hot encoding: 4x4 grid with max_tile+1 channels
            self.observation_space = spaces.Box(
                low=0, high=1, shape=(max_tile + 1, 4, 4), dtype=np.float32
            )
        else:  # log2
            self.observation_space = spaces.Box(
                low=0, high=max_tile, shape=(4, 4), dtype=np.float32
            )

        # Initialize game state
        self.board = None
        self.score = 0
        self.max_tile_achieved = 0
        self.steps = 0
        self.invalid_moves = 0

        # Pre-compute move tables for optimization
        self._precompute_move_tables()

    def _precompute_move_tables(self):
        """Pre-compute all possible row transformations for speed."""
        # For a row of 4 tiles with values 0-17, we pre-compute the result
        # This is a common optimization for 2048 AI
        self.move_left_table = {}
        self.move_score_table = {}

        # We'll compute on-the-fly for now, can optimize later
        pass

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.max_tile_achieved = 0
        self.steps = 0
        self.invalid_moves = 0

        # Add two random tiles
        self._add_random_tile()
        self._add_random_tile()

        return self._get_obs(), self._get_info()

    def _add_random_tile(self) -> bool:
        """Add a random tile (90% chance of 2, 10% chance of 4)."""
        empty_cells = np.argwhere(self.board == 0)
        if len(empty_cells) == 0:
            return False

        idx = self.np_random.choice(len(empty_cells))
        row, col = empty_cells[idx]

        # 90% chance of 2 (encoded as 1), 10% chance of 4 (encoded as 2)
        self.board[row, col] = 1 if self.np_random.random() < 0.9 else 2
        return True

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        self.steps += 1

        # Save state for comparison
        old_board = self.board.copy()
        old_score = self.score

        # Execute move
        moved, merge_score = self._move(action)
        self.score += merge_score

        # Track max tile
        max_val = np.max(self.board)
        if max_val > self.max_tile_achieved:
            self.max_tile_achieved = max_val

        # Calculate reward
        reward = self._calculate_reward(merge_score, moved, old_board)

        # Add new tile if board changed
        if moved:
            self._add_random_tile()
        else:
            self.invalid_moves += 1

        # Check termination
        terminated = self._is_game_over()
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _move(self, action: int) -> Tuple[bool, int]:
        """
        Execute a move in the given direction.
        Returns (moved, score_gained).
        """
        # Rotate board so we always move left
        rotations = {self.UP: 1, self.RIGHT: 2, self.DOWN: 3, self.LEFT: 0}
        rot = rotations[action]

        board = np.rot90(self.board, rot)
        new_board, score = self._move_left(board)
        moved = not np.array_equal(board, new_board)

        # Rotate back
        self.board = np.rot90(new_board, -rot)

        return moved, score

    def _move_left(self, board: np.ndarray) -> Tuple[np.ndarray, int]:
        """Move all tiles left and merge."""
        new_board = np.zeros_like(board)
        score = 0

        for i in range(4):
            row = board[i]
            new_row, row_score = self._merge_row(row)
            new_board[i] = new_row
            score += row_score

        return new_board, score

    def _merge_row(self, row: np.ndarray) -> Tuple[np.ndarray, int]:
        """Merge a single row to the left."""
        # Remove zeros
        non_zero = row[row != 0]

        if len(non_zero) == 0:
            return np.zeros(4, dtype=np.int32), 0

        # Merge adjacent equal tiles
        merged = []
        score = 0
        i = 0

        while i < len(non_zero):
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                # Merge tiles
                new_val = non_zero[i] + 1
                merged.append(new_val)
                score += 2 ** new_val  # Score is the actual tile value
                i += 2
            else:
                merged.append(non_zero[i])
                i += 1

        # Pad with zeros
        result = np.zeros(4, dtype=np.int32)
        result[:len(merged)] = merged

        return result, score

    def _calculate_reward(
        self,
        merge_score: int,
        moved: bool,
        old_board: np.ndarray
    ) -> float:
        """Calculate reward based on the configured mode."""
        if self.reward_mode == "score":
            return float(merge_score)

        elif self.reward_mode == "log_score":
            # Log-scaled reward for better learning stability
            return np.log2(merge_score + 1) if merge_score > 0 else 0.0

        elif self.reward_mode == "shaped":
            # Shaped reward with multiple components
            reward = 0.0

            # Base score reward
            reward += merge_score * 0.01

            # Penalty for invalid moves
            if not moved:
                reward -= 10.0

            # Reward for keeping max tile in corner
            max_val = np.max(self.board)
            corners = [self.board[0, 0], self.board[0, 3],
                      self.board[3, 0], self.board[3, 3]]
            if max_val in corners:
                reward += 1.0

            # Reward for monotonic rows/columns
            reward += self._monotonicity_reward() * 0.1

            # Reward for empty cells
            empty_count = np.sum(self.board == 0)
            reward += empty_count * 0.1

            # Reward for smoothness (similar values adjacent)
            reward += self._smoothness_reward() * 0.1

            return reward

        return float(merge_score)

    def _monotonicity_reward(self) -> float:
        """Reward for having monotonic rows/columns (important for 2048 strategy)."""
        reward = 0.0

        for i in range(4):
            row = self.board[i]
            col = self.board[:, i]

            # Check if row is monotonically increasing or decreasing
            if np.all(row[:-1] <= row[1:]) or np.all(row[:-1] >= row[1:]):
                reward += 1.0
            if np.all(col[:-1] <= col[1:]) or np.all(col[:-1] >= col[1:]):
                reward += 1.0

        return reward

    def _smoothness_reward(self) -> float:
        """Reward for smoothness (adjacent tiles with similar values)."""
        smoothness = 0.0

        for i in range(4):
            for j in range(4):
                if self.board[i, j] != 0:
                    value = self.board[i, j]
                    # Check right neighbor
                    if j + 1 < 4 and self.board[i, j + 1] != 0:
                        smoothness -= abs(value - self.board[i, j + 1])
                    # Check down neighbor
                    if i + 1 < 4 and self.board[i + 1, j] != 0:
                        smoothness -= abs(value - self.board[i + 1, j])

        return smoothness

    def _is_game_over(self) -> bool:
        """Check if the game is over (no valid moves)."""
        # If there are empty cells, game continues
        if np.any(self.board == 0):
            return False

        # Check for possible merges
        for i in range(4):
            for j in range(4):
                val = self.board[i, j]
                # Check right
                if j + 1 < 4 and self.board[i, j + 1] == val:
                    return False
                # Check down
                if i + 1 < 4 and self.board[i + 1, j] == val:
                    return False

        return True

    def _get_obs(self) -> np.ndarray:
        """Get observation based on configured mode."""
        if self.obs_mode == "raw":
            # Convert log2 values to actual tile values
            obs = np.where(self.board > 0, 2 ** self.board, 0).astype(np.float32)
        elif self.obs_mode == "onehot":
            # One-hot encoding
            obs = np.zeros((self.max_tile + 1, 4, 4), dtype=np.float32)
            for i in range(4):
                for j in range(4):
                    obs[self.board[i, j], i, j] = 1.0
        else:  # log2
            obs = self.board.astype(np.float32)

        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Get info dictionary."""
        return {
            "score": self.score,
            "max_tile": 2 ** self.max_tile_achieved if self.max_tile_achieved > 0 else 0,
            "max_tile_log2": self.max_tile_achieved,
            "steps": self.steps,
            "invalid_moves": self.invalid_moves,
            "empty_cells": int(np.sum(self.board == 0)),
        }

    def get_valid_actions(self) -> np.ndarray:
        """Return mask of valid actions."""
        valid = np.zeros(4, dtype=bool)

        for action in range(4):
            # Test if move would change the board
            old_board = self.board.copy()
            moved, _ = self._move(action)
            self.board = old_board  # Restore
            valid[action] = moved

        # Actually we need to restore properly, let's rewrite
        valid = np.zeros(4, dtype=bool)
        for action in range(4):
            valid[action] = self._is_valid_action(action)

        return valid

    def _is_valid_action(self, action: int) -> bool:
        """Check if an action is valid (would change the board)."""
        # Create a copy and test
        test_board = self.board.copy()

        rotations = {self.UP: 1, self.RIGHT: 2, self.DOWN: 3, self.LEFT: 0}
        rot = rotations[action]

        board = np.rot90(test_board, rot)
        new_board, _ = self._move_left(board)

        return not np.array_equal(board, new_board)

    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "human":
            print(self._render_ansi())
        elif self.render_mode == "rgb_array":
            return self._render_rgb()
        return None

    def _render_ansi(self) -> str:
        """Render as ASCII string."""
        lines = [f"Score: {self.score}  Max Tile: {2**self.max_tile_achieved if self.max_tile_achieved > 0 else 0}"]
        lines.append("+" + "-" * 29 + "+")

        for row in self.board:
            cells = []
            for val in row:
                if val == 0:
                    cells.append("      ")
                else:
                    cells.append(f"{2**val:^6}")
            lines.append("|" + "|".join(cells) + "|")
            lines.append("+" + "-" * 29 + "+")

        return "\n".join(lines)

    def _render_rgb(self) -> np.ndarray:
        """Render as RGB array."""
        # Color map for tiles
        colors = {
            0: (205, 193, 180),
            1: (238, 228, 218),   # 2
            2: (237, 224, 200),   # 4
            3: (242, 177, 121),   # 8
            4: (245, 149, 99),    # 16
            5: (246, 124, 95),    # 32
            6: (246, 94, 59),     # 64
            7: (237, 207, 114),   # 128
            8: (237, 204, 97),    # 256
            9: (237, 200, 80),    # 512
            10: (237, 197, 63),   # 1024
            11: (237, 194, 46),   # 2048
            12: (60, 58, 50),     # 4096+
        }

        tile_size = 100
        img = np.zeros((4 * tile_size, 4 * tile_size, 3), dtype=np.uint8)

        for i in range(4):
            for j in range(4):
                val = min(self.board[i, j], 12)
                color = colors.get(val, colors[12])
                y1, y2 = i * tile_size, (i + 1) * tile_size
                x1, x2 = j * tile_size, (j + 1) * tile_size
                img[y1:y2, x1:x2] = color

        return img

    def clone(self) -> "Game2048Env":
        """Create a deep copy of the environment."""
        new_env = Game2048Env(
            render_mode=self.render_mode,
            obs_mode=self.obs_mode,
            reward_mode=self.reward_mode,
            max_tile=self.max_tile,
        )
        new_env.board = self.board.copy()
        new_env.score = self.score
        new_env.max_tile_achieved = self.max_tile_achieved
        new_env.steps = self.steps
        new_env.invalid_moves = self.invalid_moves
        return new_env


# Register with Gymnasium
gym.register(
    id="2048-v0",
    entry_point="game.env:Game2048Env",
)
