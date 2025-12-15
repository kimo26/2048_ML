"""
Training Logger with TensorBoard Support

Provides comprehensive logging for RL training including:
- Episode statistics
- Training metrics
- Model checkpoints
- Visualization
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import deque
import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn


class TrainingLogger:
    """
    Comprehensive training logger with TensorBoard and console output.

    Args:
        log_dir: Directory for logs
        experiment_name: Name for this experiment
        use_tensorboard: Whether to use TensorBoard logging
        console_log_freq: How often to print to console (episodes)
        save_freq: How often to save checkpoints (episodes)
    """

    def __init__(
        self,
        log_dir: str = "logs",
        experiment_name: Optional[str] = None,
        use_tensorboard: bool = True,
        console_log_freq: int = 10,
        save_freq: int = 100,
    ):
        # Create log directory
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.experiment_name = experiment_name
        self.console_log_freq = console_log_freq
        self.save_freq = save_freq

        # TensorBoard
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        if self.use_tensorboard:
            self.writer = SummaryWriter(self.log_dir / "tensorboard")
        else:
            self.writer = None

        # Console
        self.console = Console()

        # Statistics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_max_tiles: List[int] = []
        self.episode_scores: List[int] = []

        # Rolling averages
        self.rolling_window = 100
        self.rolling_rewards = deque(maxlen=self.rolling_window)
        self.rolling_scores = deque(maxlen=self.rolling_window)
        self.rolling_max_tiles = deque(maxlen=self.rolling_window)

        # Training metrics
        self.training_losses: List[float] = []
        self.training_q_values: List[float] = []

        # Timing
        self.start_time = time.time()
        self.episode_start_time = time.time()

        # Best metrics for checkpointing
        self.best_score = 0
        self.best_max_tile = 0
        self.best_avg_score = 0

        # Milestone tracking
        self.milestones = {
            512: False,
            1024: False,
            2048: False,
            4096: False,
            8192: False,
            16384: False,
        }

    def log_episode(
        self,
        episode: int,
        reward: float,
        length: int,
        score: int,
        max_tile: int,
        info: Optional[Dict[str, Any]] = None,
    ):
        """Log episode statistics."""
        # Store statistics
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.episode_scores.append(score)
        self.episode_max_tiles.append(max_tile)

        # Rolling averages
        self.rolling_rewards.append(reward)
        self.rolling_scores.append(score)
        self.rolling_max_tiles.append(max_tile)

        # Check milestones
        self._check_milestones(max_tile, episode)

        # Update best metrics
        if score > self.best_score:
            self.best_score = score

        if max_tile > self.best_max_tile:
            self.best_max_tile = max_tile

        avg_score = np.mean(self.rolling_scores) if self.rolling_scores else 0
        if avg_score > self.best_avg_score:
            self.best_avg_score = avg_score

        # TensorBoard logging
        if self.use_tensorboard:
            self.writer.add_scalar("Episode/Reward", reward, episode)
            self.writer.add_scalar("Episode/Length", length, episode)
            self.writer.add_scalar("Episode/Score", score, episode)
            self.writer.add_scalar("Episode/MaxTile", max_tile, episode)

            # Rolling averages
            self.writer.add_scalar("Episode/AvgReward_100", np.mean(self.rolling_rewards), episode)
            self.writer.add_scalar("Episode/AvgScore_100", np.mean(self.rolling_scores), episode)

            # Tile distribution
            self._log_tile_distribution(episode)

            if info:
                for key, value in info.items():
                    if isinstance(value, (int, float)):
                        self.writer.add_scalar(f"Episode/{key}", value, episode)

        # Console logging
        if episode % self.console_log_freq == 0:
            self._print_episode_summary(episode)

        self.episode_start_time = time.time()

    def _check_milestones(self, max_tile: int, episode: int):
        """Check and announce milestone achievements."""
        for tile, achieved in self.milestones.items():
            if not achieved and max_tile >= tile:
                self.milestones[tile] = True
                self.console.print(
                    f"\n[bold green]🎉 MILESTONE: Reached {tile} tile at episode {episode}![/bold green]\n"
                )
                if self.use_tensorboard:
                    self.writer.add_scalar(f"Milestones/{tile}_episode", episode, episode)

    def _log_tile_distribution(self, episode: int):
        """Log distribution of max tiles achieved."""
        if len(self.episode_max_tiles) < 100:
            return

        recent_tiles = self.episode_max_tiles[-100:]

        # Count tiles
        tile_counts = {}
        for tile_log in recent_tiles:
            tile_val = 2 ** tile_log if tile_log > 0 else 0
            tile_counts[tile_val] = tile_counts.get(tile_val, 0) + 1

        # Log percentages
        for tile_val, count in tile_counts.items():
            self.writer.add_scalar(
                f"TileDistribution/{tile_val}_pct",
                count / len(recent_tiles) * 100,
                episode
            )

    def log_training_step(
        self,
        step: int,
        metrics: Dict[str, float],
    ):
        """Log training step metrics."""
        if "loss" in metrics:
            self.training_losses.append(metrics["loss"])

        if "mean_q" in metrics:
            self.training_q_values.append(metrics["mean_q"])

        if self.use_tensorboard:
            for key, value in metrics.items():
                self.writer.add_scalar(f"Training/{key}", value, step)

    def _print_episode_summary(self, episode: int):
        """Print formatted episode summary to console."""
        elapsed = time.time() - self.start_time
        eps_per_sec = episode / elapsed if elapsed > 0 else 0

        table = Table(title=f"Episode {episode}")

        table.add_column("Metric", style="cyan")
        table.add_column("Current", style="green")
        table.add_column("Avg (100)", style="yellow")
        table.add_column("Best", style="magenta")

        # Score
        current_score = self.episode_scores[-1]
        avg_score = np.mean(self.rolling_scores) if self.rolling_scores else 0
        table.add_row(
            "Score",
            f"{current_score:,}",
            f"{avg_score:,.0f}",
            f"{self.best_score:,}"
        )

        # Max Tile
        current_tile = 2 ** self.episode_max_tiles[-1] if self.episode_max_tiles[-1] > 0 else 0
        avg_tile = np.mean([2 ** t if t > 0 else 0 for t in self.rolling_max_tiles])
        best_tile = 2 ** self.best_max_tile if self.best_max_tile > 0 else 0
        table.add_row(
            "Max Tile",
            f"{current_tile:,}",
            f"{avg_tile:,.0f}",
            f"{best_tile:,}"
        )

        # Reward
        current_reward = self.episode_rewards[-1]
        avg_reward = np.mean(self.rolling_rewards) if self.rolling_rewards else 0
        max_reward = max(self.episode_rewards) if self.episode_rewards else 0
        table.add_row(
            "Reward",
            f"{current_reward:,.0f}",
            f"{avg_reward:,.0f}",
            f"{max_reward:,.0f}"
        )

        # Steps
        current_steps = self.episode_lengths[-1]
        avg_steps = np.mean(list(self.rolling_rewards)[-100:]) if self.rolling_rewards else 0
        table.add_row(
            "Steps",
            f"{current_steps}",
            f"{np.mean(self.episode_lengths[-100:]):.0f}",
            ""
        )

        self.console.print(table)

        # Additional info
        self.console.print(
            f"[dim]Time: {elapsed/60:.1f}min | "
            f"Speed: {eps_per_sec:.1f} eps/sec | "
            f"Loss: {np.mean(self.training_losses[-100:]) if self.training_losses else 0:.4f}[/dim]"
        )

    def save_stats(self):
        """Save all statistics to disk."""
        stats = {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_scores": self.episode_scores,
            "episode_max_tiles": self.episode_max_tiles,
            "training_losses": self.training_losses,
            "best_score": self.best_score,
            "best_max_tile": self.best_max_tile,
            "milestones": self.milestones,
        }

        with open(self.log_dir / "stats.json", "w") as f:
            json.dump(stats, f)

    def close(self):
        """Close logger and save final stats."""
        self.save_stats()

        if self.use_tensorboard:
            self.writer.close()

        # Print final summary
        self.console.print("\n[bold]Training Complete![/bold]")
        self.console.print(f"Total episodes: {len(self.episode_rewards)}")
        self.console.print(f"Best score: {self.best_score:,}")
        self.console.print(f"Best max tile: {2 ** self.best_max_tile if self.best_max_tile > 0 else 0:,}")
        self.console.print(f"Total time: {(time.time() - self.start_time) / 60:.1f} minutes")

        # Milestone summary
        achieved = [tile for tile, done in self.milestones.items() if done]
        if achieved:
            self.console.print(f"Milestones achieved: {achieved}")


class EvaluationLogger:
    """Logger for evaluation runs."""

    def __init__(self, num_episodes: int):
        self.num_episodes = num_episodes
        self.console = Console()
        self.results: List[Dict] = []

    def log_episode(self, episode: int, score: int, max_tile: int, steps: int):
        """Log evaluation episode."""
        self.results.append({
            "episode": episode,
            "score": score,
            "max_tile": max_tile,
            "steps": steps,
        })

    def print_summary(self):
        """Print evaluation summary."""
        scores = [r["score"] for r in self.results]
        tiles = [r["max_tile"] for r in self.results]

        table = Table(title="Evaluation Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Episodes", str(len(self.results)))
        table.add_row("Avg Score", f"{np.mean(scores):,.0f}")
        table.add_row("Max Score", f"{max(scores):,}")
        table.add_row("Std Score", f"{np.std(scores):,.0f}")

        # Tile distribution
        tile_counts = {}
        for tile_log in tiles:
            tile_val = 2 ** tile_log if tile_log > 0 else 0
            tile_counts[tile_val] = tile_counts.get(tile_val, 0) + 1

        table.add_row("", "")  # Separator
        table.add_row("[bold]Tile Distribution[/bold]", "")

        for tile_val in sorted(tile_counts.keys(), reverse=True):
            count = tile_counts[tile_val]
            pct = count / len(self.results) * 100
            table.add_row(f"  {tile_val:,}", f"{count} ({pct:.1f}%)")

        self.console.print(table)

        return {
            "mean_score": np.mean(scores),
            "max_score": max(scores),
            "std_score": np.std(scores),
            "tile_distribution": tile_counts,
        }
