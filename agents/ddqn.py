"""
Double DQN Agent Implementation

Features:
- Double DQN for reduced overestimation
- Support for multiple network architectures (CNN, Transformer, Hybrid)
- Prioritized Experience Replay
- N-step returns
- Soft/hard target network updates
- Action masking for invalid moves
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Tuple, Union, List
from pathlib import Path
import json

from models.cnn import CNNDuelingDQN, CNNDuelingDQNSmall, CNNDuelingDQNLarge
from models.transformer import TransformerDQN, TransformerDQNSmall, TransformerDQNLarge, HybridCNNTransformerDQN
from utils.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer, NStepReplayBuffer


class DDQNAgent:
    """
    Double Deep Q-Network Agent.

    Implements the DDQN algorithm with various enhancements:
    - Dueling network architecture
    - Prioritized Experience Replay
    - N-step returns
    - Noisy networks (optional, for CNN)

    Args:
        state_shape: Shape of the state observation
        num_actions: Number of possible actions
        architecture: Network architecture ('cnn', 'cnn_small', 'cnn_large',
                      'transformer', 'transformer_small', 'transformer_large', 'hybrid')
        gamma: Discount factor
        lr: Learning rate
        buffer_size: Replay buffer capacity
        batch_size: Training batch size
        target_update_freq: Steps between target network updates
        tau: Soft update coefficient (1.0 = hard update)
        use_per: Whether to use Prioritized Experience Replay
        n_step: Number of steps for n-step returns (1 = standard)
        device: Device to run on ('cuda', 'cpu', or 'auto')
    """

    ARCHITECTURES = {
        "cnn": CNNDuelingDQN,
        "cnn_small": CNNDuelingDQNSmall,
        "cnn_large": CNNDuelingDQNLarge,
        "transformer": TransformerDQN,
        "transformer_small": TransformerDQNSmall,
        "transformer_large": TransformerDQNLarge,
        "hybrid": HybridCNNTransformerDQN,
    }

    def __init__(
        self,
        state_shape: Tuple[int, ...],
        num_actions: int = 4,
        architecture: str = "cnn",
        gamma: float = 0.99,
        lr: float = 1e-4,
        buffer_size: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 1000,
        tau: float = 1.0,
        use_per: bool = True,
        n_step: int = 3,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 100000,
        device: str = "auto",
    ):
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.state_shape = state_shape
        self.num_actions = num_actions
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.tau = tau
        self.use_per = use_per
        self.n_step = n_step
        self.architecture_name = architecture

        # Epsilon-greedy parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Counters
        self.steps = 0
        self.updates = 0
        self.episodes = 0

        # Create networks
        input_channels = state_shape[0] if len(state_shape) == 3 else 1

        NetworkClass = self.ARCHITECTURES.get(architecture)
        if NetworkClass is None:
            raise ValueError(f"Unknown architecture: {architecture}. "
                           f"Available: {list(self.ARCHITECTURES.keys())}")

        # Initialize networks based on architecture type
        if architecture.startswith("transformer"):
            self.online_net = NetworkClass(num_tiles=18, num_actions=num_actions).to(self.device)
            self.target_net = NetworkClass(num_tiles=18, num_actions=num_actions).to(self.device)
        elif architecture == "hybrid":
            self.online_net = NetworkClass(input_channels=input_channels, num_actions=num_actions).to(self.device)
            self.target_net = NetworkClass(input_channels=input_channels, num_actions=num_actions).to(self.device)
        else:  # CNN variants
            self.online_net = NetworkClass(input_channels=input_channels, num_actions=num_actions).to(self.device)
            self.target_net = NetworkClass(input_channels=input_channels, num_actions=num_actions).to(self.device)

        # Copy weights to target
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=50000, gamma=0.9)

        # Replay buffer
        if n_step > 1:
            self.replay_buffer = NStepReplayBuffer(
                buffer_size, state_shape, n_step=n_step, gamma=gamma, use_per=use_per
            )
            # Adjust gamma for n-step
            self.gamma_n = gamma ** n_step
        else:
            if use_per:
                self.replay_buffer = PrioritizedReplayBuffer(buffer_size, state_shape)
            else:
                self.replay_buffer = ReplayBuffer(buffer_size, state_shape)
            self.gamma_n = gamma

        # Training stats
        self.training_stats = {
            "losses": [],
            "q_values": [],
            "td_errors": [],
            "epsilon": [],
        }

    @property
    def epsilon(self) -> float:
        """Current exploration rate."""
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
               np.exp(-self.steps / self.epsilon_decay)

    def select_action(
        self,
        state: np.ndarray,
        valid_actions: Optional[np.ndarray] = None,
        training: bool = True,
    ) -> int:
        """
        Select an action using epsilon-greedy (or noisy exploration).

        Args:
            state: Current state observation
            valid_actions: Boolean mask of valid actions
            training: Whether we're in training mode

        Returns:
            Selected action index
        """
        self.steps += 1

        # Reset noise for noisy networks
        self.online_net.reset_noise()

        # Convert state to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        valid_tensor = torch.BoolTensor(valid_actions).unsqueeze(0).to(self.device) if valid_actions is not None else None

        # Get action
        eps = self.epsilon if training else 0.0
        action, _ = self.online_net.get_action(state_tensor, valid_tensor, eps)

        return action

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        Perform one training step.

        Returns:
            Dictionary of training metrics, or None if buffer too small
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample batch
        batch = self.replay_buffer.sample(self.batch_size)

        # Move to device
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_states = batch["next_states"].to(self.device)
        dones = batch["dones"].to(self.device)
        weights = batch["weights"].to(self.device)

        # Reset noise
        self.online_net.reset_noise()
        self.target_net.reset_noise()

        # Compute current Q values
        current_q = self.online_net(states)
        current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: use online net to select action, target net to evaluate
        with torch.no_grad():
            # Online net selects best action
            next_q_online = self.online_net(next_states)
            best_actions = next_q_online.argmax(dim=1)

            # Target net evaluates the selected action
            next_q_target = self.target_net(next_states)
            next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

            # Compute target
            target_q = rewards + self.gamma_n * next_q * (1 - dones)

        # Compute TD error
        td_error = target_q - current_q

        # Weighted loss for PER
        loss = (weights * td_error.pow(2)).mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)

        self.optimizer.step()
        self.scheduler.step()

        # Update priorities in PER
        if self.use_per:
            td_errors_np = td_error.detach().cpu().numpy()
            self.replay_buffer.update_priorities(batch["indices"], td_errors_np)

        self.updates += 1

        # Update target network
        if self.updates % self.target_update_freq == 0:
            self._update_target_network()

        # Compute metrics
        metrics = {
            "loss": loss.item(),
            "mean_q": current_q.mean().item(),
            "max_q": current_q.max().item(),
            "mean_td_error": td_error.abs().mean().item(),
            "epsilon": self.epsilon,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

        # Store stats
        self.training_stats["losses"].append(metrics["loss"])
        self.training_stats["q_values"].append(metrics["mean_q"])
        self.training_stats["td_errors"].append(metrics["mean_td_error"])
        self.training_stats["epsilon"].append(metrics["epsilon"])

        return metrics

    def _update_target_network(self):
        """Update target network (soft or hard update)."""
        if self.tau >= 1.0:
            # Hard update
            self.target_net.load_state_dict(self.online_net.state_dict())
        else:
            # Soft update
            for target_param, online_param in zip(
                self.target_net.parameters(), self.online_net.parameters()
            ):
                target_param.data.copy_(
                    self.tau * online_param.data + (1 - self.tau) * target_param.data
                )

    def save(self, path: Union[str, Path], save_buffer: bool = False):
        """
        Save agent state to disk.

        Args:
            path: Directory path to save to
            save_buffer: Whether to save the replay buffer (can be large)
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save networks
        torch.save(self.online_net.state_dict(), path / "online_net.pt")
        torch.save(self.target_net.state_dict(), path / "target_net.pt")
        torch.save(self.optimizer.state_dict(), path / "optimizer.pt")
        torch.save(self.scheduler.state_dict(), path / "scheduler.pt")

        # Save config and stats
        config = {
            "state_shape": self.state_shape,
            "num_actions": self.num_actions,
            "architecture": self.architecture_name,
            "gamma": self.gamma,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "target_update_freq": self.target_update_freq,
            "tau": self.tau,
            "use_per": self.use_per,
            "n_step": self.n_step,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "steps": self.steps,
            "updates": self.updates,
            "episodes": self.episodes,
        }

        with open(path / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        # Optionally save replay buffer
        if save_buffer:
            np.savez(
                path / "replay_buffer.npz",
                states=self.replay_buffer.states[:len(self.replay_buffer)],
                actions=self.replay_buffer.actions[:len(self.replay_buffer)],
                rewards=self.replay_buffer.rewards[:len(self.replay_buffer)],
                next_states=self.replay_buffer.next_states[:len(self.replay_buffer)],
                dones=self.replay_buffer.dones[:len(self.replay_buffer)],
            )

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "auto") -> "DDQNAgent":
        """
        Load agent from disk.

        Args:
            path: Directory path to load from
            device: Device to load to

        Returns:
            Loaded DDQNAgent
        """
        path = Path(path)

        # Load config
        with open(path / "config.json", "r") as f:
            config = json.load(f)

        # Create agent
        agent = cls(
            state_shape=tuple(config["state_shape"]),
            num_actions=config["num_actions"],
            architecture=config["architecture"],
            gamma=config["gamma"],
            lr=config["lr"],
            batch_size=config["batch_size"],
            target_update_freq=config["target_update_freq"],
            tau=config["tau"],
            use_per=config["use_per"],
            n_step=config["n_step"],
            epsilon_start=config["epsilon_start"],
            epsilon_end=config["epsilon_end"],
            epsilon_decay=config["epsilon_decay"],
            device=device,
        )

        # Load network weights
        agent.online_net.load_state_dict(
            torch.load(path / "online_net.pt", map_location=agent.device)
        )
        agent.target_net.load_state_dict(
            torch.load(path / "target_net.pt", map_location=agent.device)
        )
        agent.optimizer.load_state_dict(
            torch.load(path / "optimizer.pt", map_location=agent.device)
        )
        agent.scheduler.load_state_dict(
            torch.load(path / "scheduler.pt", map_location=agent.device)
        )

        # Restore counters
        agent.steps = config["steps"]
        agent.updates = config["updates"]
        agent.episodes = config["episodes"]

        return agent

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions given a state."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_tensor)
            return q_values.cpu().numpy()[0]

    def get_action_probs(self, state: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Get action probabilities using softmax over Q-values."""
        q_values = self.get_q_values(state)
        exp_q = np.exp((q_values - q_values.max()) / temperature)
        return exp_q / exp_q.sum()

    def set_eval_mode(self):
        """Set networks to evaluation mode."""
        self.online_net.eval()
        self.target_net.eval()

    def set_train_mode(self):
        """Set networks to training mode."""
        self.online_net.train()
        self.target_net.eval()  # Target always in eval mode
