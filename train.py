#!/usr/bin/env python3
"""
Training script for 2048 DDQN Agent

Usage:
    python train.py --architecture cnn --episodes 10000
    python train.py --architecture transformer --episodes 10000
    python train.py --architecture hybrid --episodes 10000

See python train.py --help for all options.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from tqdm import tqdm

from game.env import Game2048Env
from agents.ddqn import DDQNAgent
from utils.logger import TrainingLogger
from utils.visualization import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DDQN Agent for 2048",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Environment settings
    parser.add_argument(
        "--obs-mode",
        type=str,
        default="onehot",
        choices=["raw", "onehot", "log2"],
        help="Observation mode for the environment",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="score",
        choices=["score", "log_score", "shaped"],
        help="Reward shaping mode",
    )

    # Architecture
    parser.add_argument(
        "--architecture",
        type=str,
        default="cnn",
        choices=["cnn", "cnn_small", "cnn_large", "transformer", "transformer_small", "transformer_large", "hybrid"],
        help="Network architecture to use",
    )

    # Training hyperparameters
    parser.add_argument("--episodes", type=int, default=50000, help="Number of training episodes")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--buffer-size", type=int, default=100000, help="Replay buffer size")
    parser.add_argument("--target-update-freq", type=int, default=1000, help="Target network update frequency")
    parser.add_argument("--tau", type=float, default=1.0, help="Soft update coefficient (1.0 = hard update)")

    # Exploration
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial exploration rate")
    parser.add_argument("--epsilon-end", type=float, default=0.01, help="Final exploration rate")
    parser.add_argument("--epsilon-decay", type=int, default=100000, help="Exploration decay steps")

    # Advanced features
    parser.add_argument("--use-per", action="store_true", default=True, help="Use Prioritized Experience Replay")
    parser.add_argument("--no-per", dest="use_per", action="store_false", help="Disable PER")
    parser.add_argument("--n-step", type=int, default=3, help="N-step returns (1 = standard)")

    # Logging
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for logs")
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name")
    parser.add_argument("--log-freq", type=int, default=10, help="Console logging frequency (episodes)")
    parser.add_argument("--save-freq", type=int, default=500, help="Model save frequency (episodes)")

    # Training updates
    parser.add_argument("--train-freq", type=int, default=1, help="Training steps per environment step")
    parser.add_argument("--warmup-steps", type=int, default=1000, help="Steps before training starts")

    # Misc
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    return parser.parse_args()


def train(args):
    """Main training loop."""

    # Set seed
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)

    # Create environment
    env = Game2048Env(obs_mode=args.obs_mode, reward_mode=args.reward_mode)

    # Get state shape
    state_shape = env.observation_space.shape

    # Create or load agent
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        agent = DDQNAgent.load(args.resume, device=args.device)
    else:
        agent = DDQNAgent(
            state_shape=state_shape,
            num_actions=4,
            architecture=args.architecture,
            gamma=args.gamma,
            lr=args.lr,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            target_update_freq=args.target_update_freq,
            tau=args.tau,
            use_per=args.use_per,
            n_step=args.n_step,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            device=args.device,
        )

    # Create logger
    experiment_name = args.experiment_name or f"{args.architecture}_{args.obs_mode}"
    logger = TrainingLogger(
        log_dir=args.log_dir,
        experiment_name=experiment_name,
        console_log_freq=args.log_freq,
        save_freq=args.save_freq,
    )

    # Print configuration
    print("\n" + "=" * 60)
    print("2048 DDQN Training")
    print("=" * 60)
    print(f"Architecture: {args.architecture}")
    print(f"Observation mode: {args.obs_mode}")
    print(f"Reward mode: {args.reward_mode}")
    print(f"Device: {agent.device}")
    print(f"PER: {args.use_per}, N-step: {args.n_step}")
    print(f"Learning rate: {args.lr}")
    print(f"Buffer size: {args.buffer_size:,}")
    print(f"Target update freq: {args.target_update_freq}")
    print("=" * 60 + "\n")

    # Count parameters
    num_params = sum(p.numel() for p in agent.online_net.parameters())
    print(f"Model parameters: {num_params:,}\n")

    # Training loop
    total_steps = 0
    best_avg_score = 0

    try:
        for episode in tqdm(range(1, args.episodes + 1), desc="Training"):
            state, info = env.reset()
            episode_reward = 0
            episode_steps = 0
            done = False

            while not done:
                # Get valid actions
                valid_actions = env.get_valid_actions()

                # Select action
                action = agent.select_action(state, valid_actions, training=True)

                # Environment step
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                # Store transition
                agent.store_transition(state, action, reward, next_state, done)

                # Training
                if total_steps >= args.warmup_steps:
                    for _ in range(args.train_freq):
                        metrics = agent.train_step()
                        if metrics:
                            logger.log_training_step(agent.updates, metrics)

                state = next_state
                episode_reward += reward
                episode_steps += 1
                total_steps += 1

            # Log episode
            agent.episodes = episode
            logger.log_episode(
                episode=episode,
                reward=episode_reward,
                length=episode_steps,
                score=info["score"],
                max_tile=info["max_tile"],
                info={"invalid_moves": info["invalid_moves"]},
            )

            # Save checkpoint
            if episode % args.save_freq == 0:
                checkpoint_path = Path(logger.log_dir) / "checkpoints" / f"episode_{episode}"
                agent.save(checkpoint_path)

                # Save best model
                recent_scores = logger.episode_scores[-100:]
                avg_score = np.mean(recent_scores) if recent_scores else 0
                if avg_score > best_avg_score:
                    best_avg_score = avg_score
                    best_path = Path(logger.log_dir) / "checkpoints" / "best"
                    agent.save(best_path)

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")

    finally:
        # Save final model
        final_path = Path(logger.log_dir) / "checkpoints" / "final"
        agent.save(final_path)
        print(f"\nFinal model saved to: {final_path}")

        # Close logger
        logger.close()

        # Plot training curves
        visualizer = Visualizer()
        try:
            visualizer.plot_training_curves(
                logger.episode_scores,
                logger.episode_max_tiles,
                logger.training_losses,
                save_path=str(Path(logger.log_dir) / "training_curves.png"),
            )
            visualizer.plot_tile_distribution(
                logger.episode_max_tiles,
                save_path=str(Path(logger.log_dir) / "tile_distribution.png"),
            )
        except Exception as e:
            print(f"Could not generate plots: {e}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
