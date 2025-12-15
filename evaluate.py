#!/usr/bin/env python3
"""
Evaluation script for trained 2048 DDQN agents.

Usage:
    python evaluate.py --checkpoint logs/checkpoints/best --episodes 100
    python evaluate.py --checkpoint logs/checkpoints/best --render
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import torch
from tqdm import tqdm
import time

from game.env import Game2048Env
from agents.ddqn import DDQNAgent
from utils.logger import EvaluationLogger
from utils.visualization import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained 2048 DDQN Agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render game during evaluation",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between moves when rendering (seconds)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use",
    )
    parser.add_argument(
        "--save-gif",
        type=str,
        default=None,
        help="Save best game as GIF to this path",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print details for each episode",
    )

    return parser.parse_args()


def evaluate_episode(
    agent: DDQNAgent,
    env: Game2048Env,
    render: bool = False,
    delay: float = 0.1,
) -> Dict:
    """Run a single evaluation episode."""
    state, info = env.reset()
    done = False
    episode_reward = 0
    steps = 0

    # For recording
    boards = [env.board.copy()]
    scores = [0]
    actions = []

    while not done:
        # Get valid actions
        valid_actions = env.get_valid_actions()

        # Select action (no exploration)
        action = agent.select_action(state, valid_actions, training=False)

        # Environment step
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        episode_reward += reward
        steps += 1

        # Record
        boards.append(env.board.copy())
        scores.append(info["score"])
        actions.append(action)

        if render:
            print("\033[H\033[J")  # Clear screen
            print(env._render_ansi())
            print(f"\nStep: {steps} | Action: {env.ACTION_NAMES[action]}")
            time.sleep(delay)

    return {
        "reward": episode_reward,
        "score": info["score"],
        "max_tile": info["max_tile_log2"],
        "steps": steps,
        "boards": boards,
        "scores": scores,
        "actions": actions,
    }


def evaluate(args):
    """Main evaluation function."""
    # Load agent
    print(f"Loading model from: {args.checkpoint}")
    agent = DDQNAgent.load(args.checkpoint, device=args.device)
    agent.set_eval_mode()

    print(f"Architecture: {agent.architecture_name}")
    print(f"Episodes trained: {agent.episodes}")
    print(f"Device: {agent.device}")

    # Create environment
    env = Game2048Env(obs_mode="onehot")

    # Run evaluation
    logger = EvaluationLogger(args.episodes)
    best_game = None
    best_score = 0

    print(f"\nRunning {args.episodes} evaluation episodes...")

    for episode in tqdm(range(args.episodes), disable=args.verbose):
        result = evaluate_episode(agent, env, render=args.render, delay=args.delay)

        logger.log_episode(
            episode=episode + 1,
            score=result["score"],
            max_tile=result["max_tile"],
            steps=result["steps"],
        )

        # Track best game
        if result["score"] > best_score:
            best_score = result["score"]
            best_game = result

        if args.verbose:
            max_tile = 2 ** result["max_tile"] if result["max_tile"] > 0 else 0
            print(f"Episode {episode + 1}: Score={result['score']:,}, "
                  f"Max Tile={max_tile}, Steps={result['steps']}")

    # Print summary
    print("\n" + "=" * 60)
    summary = logger.print_summary()

    # Save best game as GIF
    if args.save_gif and best_game:
        visualizer = Visualizer()
        try:
            visualizer.create_game_animation(
                best_game["boards"],
                best_game["scores"],
                best_game["actions"],
                args.save_gif,
                fps=4,
            )
        except ImportError:
            print("Could not create GIF: imageio not installed")

    return summary


def compare_models(model_paths: List[str], episodes: int = 100, device: str = "auto"):
    """Compare multiple models."""
    results = {}

    for path in model_paths:
        print(f"\nEvaluating: {path}")
        agent = DDQNAgent.load(path, device=device)
        agent.set_eval_mode()

        env = Game2048Env(obs_mode="onehot")
        scores = []
        tiles = []

        for _ in tqdm(range(episodes)):
            result = evaluate_episode(agent, env)
            scores.append(result["score"])
            tiles.append(result["max_tile"])

        results[path] = {
            "scores": scores,
            "tiles": tiles,
            "mean_score": np.mean(scores),
            "max_score": max(scores),
            "std_score": np.std(scores),
        }

        print(f"  Mean Score: {np.mean(scores):,.0f}")
        print(f"  Max Score: {max(scores):,}")

    return results


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
