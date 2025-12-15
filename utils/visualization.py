"""
Visualization utilities for 2048 RL training and gameplay.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Dict, Optional, Tuple
from pathlib import Path


# Color scheme matching the original 2048 game
TILE_COLORS = {
    0: "#CDC1B4",
    2: "#EEE4DA",
    4: "#EDE0C8",
    8: "#F2B179",
    16: "#F59563",
    32: "#F67C5F",
    64: "#F65E3B",
    128: "#EDCF72",
    256: "#EDCC61",
    512: "#EDC850",
    1024: "#EDC53F",
    2048: "#EDC22E",
    4096: "#3C3A32",
    8192: "#3C3A32",
    16384: "#3C3A32",
    32768: "#3C3A32",
    65536: "#3C3A32",
    131072: "#3C3A32",
}

TEXT_COLORS = {
    0: "#CDC1B4",
    2: "#776E65",
    4: "#776E65",
    8: "#F9F6F2",
    16: "#F9F6F2",
    32: "#F9F6F2",
    64: "#F9F6F2",
    128: "#F9F6F2",
    256: "#F9F6F2",
    512: "#F9F6F2",
    1024: "#F9F6F2",
    2048: "#F9F6F2",
    4096: "#F9F6F2",
    8192: "#F9F6F2",
    16384: "#F9F6F2",
    32768: "#F9F6F2",
    65536: "#F9F6F2",
    131072: "#F9F6F2",
}


class Visualizer:
    """Visualization tools for training and gameplay."""

    def __init__(self, save_dir: Optional[str] = None):
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def plot_board(
        self,
        board: np.ndarray,
        score: int = 0,
        title: str = "",
        ax: Optional[plt.Axes] = None,
        show: bool = True,
    ) -> Optional[plt.Figure]:
        """
        Plot the 2048 game board.

        Args:
            board: 4x4 array with log2 tile values (0 = empty)
            score: Current score
            title: Plot title
            ax: Matplotlib axes (creates new figure if None)
            show: Whether to display the plot

        Returns:
            Figure if ax was None, else None
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))
        else:
            fig = None

        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ax.set_aspect("equal")
        ax.axis("off")

        # Background
        ax.add_patch(Rectangle((0, 0), 4, 4, facecolor="#BBADA0"))

        # Draw tiles
        for i in range(4):
            for j in range(4):
                log_val = int(board[i, j])
                val = 2 ** log_val if log_val > 0 else 0

                # Tile background
                color = TILE_COLORS.get(val, "#3C3A32")
                rect = Rectangle(
                    (j + 0.05, 3 - i + 0.05),
                    0.9, 0.9,
                    facecolor=color,
                    edgecolor="#BBADA0",
                    linewidth=2,
                    radius=0.1,
                )
                ax.add_patch(rect)

                # Tile text
                if val > 0:
                    text_color = TEXT_COLORS.get(val, "#F9F6F2")
                    fontsize = 24 if val < 100 else (20 if val < 1000 else (16 if val < 10000 else 12))
                    ax.text(
                        j + 0.5, 3 - i + 0.5,
                        str(val),
                        ha="center", va="center",
                        fontsize=fontsize,
                        fontweight="bold",
                        color=text_color,
                    )

        # Title with score
        title_text = f"{title}\nScore: {score:,}" if title else f"Score: {score:,}"
        ax.set_title(title_text, fontsize=14, fontweight="bold")

        if show and fig is not None:
            plt.tight_layout()
            plt.show()

        return fig

    def plot_training_curves(
        self,
        episode_scores: List[float],
        episode_max_tiles: List[int],
        losses: Optional[List[float]] = None,
        window: int = 100,
        save_path: Optional[str] = None,
    ):
        """
        Plot training curves.

        Args:
            episode_scores: List of episode scores
            episode_max_tiles: List of max tiles (log2 values)
            losses: List of training losses
            window: Rolling average window
            save_path: Path to save the figure
        """
        n_plots = 3 if losses else 2
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots))

        # Score plot
        ax = axes[0]
        ax.plot(episode_scores, alpha=0.3, label="Episode Score")
        if len(episode_scores) >= window:
            rolling_avg = np.convolve(
                episode_scores,
                np.ones(window) / window,
                mode="valid"
            )
            ax.plot(
                range(window - 1, len(episode_scores)),
                rolling_avg,
                label=f"Rolling Avg ({window})",
                linewidth=2,
            )
        ax.set_xlabel("Episode")
        ax.set_ylabel("Score")
        ax.set_title("Training Score")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Max tile plot
        ax = axes[1]
        tiles = [2 ** t if t > 0 else 0 for t in episode_max_tiles]
        ax.plot(tiles, alpha=0.5, label="Max Tile")

        # Add milestone lines
        for milestone in [512, 1024, 2048, 4096, 8192]:
            ax.axhline(y=milestone, color="gray", linestyle="--", alpha=0.5)
            ax.text(len(tiles), milestone, f"  {milestone}", va="center", fontsize=8)

        ax.set_xlabel("Episode")
        ax.set_ylabel("Max Tile")
        ax.set_title("Maximum Tile Achieved")
        ax.set_yscale("log", base=2)
        ax.grid(True, alpha=0.3)

        # Loss plot
        if losses:
            ax = axes[2]
            ax.plot(losses, alpha=0.3, label="Loss")
            if len(losses) >= window:
                rolling_avg = np.convolve(
                    losses,
                    np.ones(window) / window,
                    mode="valid"
                )
                ax.plot(
                    range(window - 1, len(losses)),
                    rolling_avg,
                    label=f"Rolling Avg ({window})",
                    linewidth=2,
                )
            ax.set_xlabel("Training Step")
            ax.set_ylabel("Loss")
            ax.set_title("Training Loss")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved training curves to {save_path}")

        plt.show()

    def plot_tile_distribution(
        self,
        episode_max_tiles: List[int],
        last_n: int = 1000,
        save_path: Optional[str] = None,
    ):
        """
        Plot distribution of maximum tiles achieved.

        Args:
            episode_max_tiles: List of max tiles (log2 values)
            last_n: Consider only last n episodes
            save_path: Path to save the figure
        """
        tiles = episode_max_tiles[-last_n:]

        # Count tiles
        tile_counts = {}
        for tile_log in tiles:
            tile_val = 2 ** tile_log if tile_log > 0 else 0
            tile_counts[tile_val] = tile_counts.get(tile_val, 0) + 1

        # Sort by tile value
        sorted_tiles = sorted(tile_counts.keys())
        counts = [tile_counts[t] for t in sorted_tiles]
        percentages = [c / len(tiles) * 100 for c in counts]

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.bar(
            range(len(sorted_tiles)),
            percentages,
            color=[TILE_COLORS.get(t, "#3C3A32") for t in sorted_tiles],
            edgecolor="white",
            linewidth=1,
        )

        # Add percentage labels
        for bar, pct in zip(bars, percentages):
            if pct > 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{pct:.1f}%",
                    ha="center",
                    fontsize=10,
                )

        ax.set_xticks(range(len(sorted_tiles)))
        ax.set_xticklabels([str(t) for t in sorted_tiles], rotation=45)
        ax.set_xlabel("Max Tile")
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"Max Tile Distribution (last {len(tiles)} episodes)")
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        plt.show()

    def plot_q_values(
        self,
        q_values: np.ndarray,
        action_names: List[str] = None,
        board: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
    ):
        """
        Plot Q-values for each action.

        Args:
            q_values: Array of Q-values for each action
            action_names: Names for each action
            board: Optional board state to display alongside
            save_path: Path to save the figure
        """
        if action_names is None:
            action_names = ["Up", "Right", "Down", "Left"]

        if board is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            self.plot_board(board, ax=ax1, show=False)
            ax = ax2
        else:
            fig, ax = plt.subplots(figsize=(8, 5))

        colors = ["#4CAF50" if q == max(q_values) else "#2196F3" for q in q_values]
        bars = ax.bar(action_names, q_values, color=colors, edgecolor="white")

        # Add value labels
        for bar, val in zip(bars, q_values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )

        ax.set_ylabel("Q-Value")
        ax.set_title("Action Q-Values")
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        plt.show()

    def create_game_animation(
        self,
        boards: List[np.ndarray],
        scores: List[int],
        actions: List[int],
        save_path: str,
        fps: int = 2,
    ):
        """
        Create an animated GIF of a game.

        Args:
            boards: List of board states
            scores: List of scores
            actions: List of actions taken
            save_path: Path to save the GIF
            fps: Frames per second
        """
        try:
            import imageio
        except ImportError:
            print("imageio required for animation. Install with: pip install imageio")
            return

        action_names = ["↑", "→", "↓", "←"]
        frames = []

        for i, (board, score) in enumerate(zip(boards, scores)):
            fig, ax = plt.subplots(figsize=(6, 6))

            action_str = action_names[actions[i]] if i < len(actions) else ""
            title = f"Move {i}: {action_str}" if i > 0 else "Start"

            self.plot_board(board, score=score, title=title, ax=ax, show=False)

            # Convert to image
            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames.append(image)
            plt.close(fig)

        imageio.mimsave(save_path, frames, fps=fps)
        print(f"Saved animation to {save_path}")


def plot_comparison(
    results: Dict[str, Dict],
    metric: str = "scores",
    window: int = 100,
    save_path: Optional[str] = None,
):
    """
    Plot comparison of different model/experiment results.

    Args:
        results: Dictionary mapping experiment names to result dicts
        metric: Which metric to plot ('scores', 'max_tiles', 'losses')
        window: Rolling average window
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    for name, data in results.items():
        values = data.get(metric, [])
        if len(values) == 0:
            continue

        ax.plot(values, alpha=0.2, label=f"{name} (raw)")

        if len(values) >= window:
            rolling_avg = np.convolve(values, np.ones(window) / window, mode="valid")
            ax.plot(
                range(window - 1, len(values)),
                rolling_avg,
                label=f"{name} (avg)",
                linewidth=2,
            )

    ax.set_xlabel("Episode")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Model Comparison: {metric.replace('_', ' ').title()}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
