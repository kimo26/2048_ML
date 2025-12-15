"""
CNN-based Dueling DQN Architecture for 2048

Features:
- Dueling architecture (separates value and advantage streams)
- Noisy linear layers for exploration
- Residual connections for deeper networks
- Batch normalization for stable training
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class NoisyLinear(nn.Module):
    """
    Noisy Linear Layer for exploration.
    Implements Noisy Networks for Exploration (Fortunato et al., 2017)
    """

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        # Learnable parameters
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        # Factorized noise buffers
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    @staticmethod
    def _scale_noise(size: int) -> torch.Tensor:
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class ResidualBlock(nn.Module):
    """Residual convolutional block."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class CNNDuelingDQN(nn.Module):
    """
    Dueling DQN with CNN backbone for 2048.

    Architecture:
    - Input: One-hot encoded board (18 channels x 4 x 4)
    - Conv layers with residual connections
    - Dueling streams for value and advantage
    - Noisy linear layers for exploration

    Args:
        input_channels: Number of input channels (default 18 for one-hot encoding)
        num_actions: Number of possible actions (4 for 2048)
        hidden_dim: Hidden dimension size
        num_residual_blocks: Number of residual blocks
        use_noisy: Whether to use noisy linear layers
    """

    def __init__(
        self,
        input_channels: int = 18,
        num_actions: int = 4,
        hidden_dim: int = 256,
        num_residual_blocks: int = 3,
        use_noisy: bool = True,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.use_noisy = use_noisy

        # Initial convolution
        self.conv_input = nn.Sequential(
            nn.Conv2d(input_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(256) for _ in range(num_residual_blocks)]
        )

        # Calculate flattened size after convolutions
        # Input is 4x4, no pooling, so output is still 4x4
        self.flatten_size = 256 * 4 * 4

        # Linear layer selection
        Linear = NoisyLinear if use_noisy else nn.Linear

        # Shared feature extraction
        self.fc_shared = nn.Sequential(
            Linear(self.flatten_size, hidden_dim),
            nn.ReLU(),
        )

        # Value stream (estimates state value V(s))
        self.value_stream = nn.Sequential(
            Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            Linear(hidden_dim // 2, 1),
        )

        # Advantage stream (estimates advantage A(s, a))
        self.advantage_stream = nn.Sequential(
            Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            Linear(hidden_dim // 2, num_actions),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, 4, 4)

        Returns:
            Q-values of shape (batch, num_actions)
        """
        # Convolutional feature extraction
        features = self.conv_input(x)
        features = self.residual_blocks(features)

        # Flatten and shared processing
        features = features.view(features.size(0), -1)
        features = self.fc_shared(features)

        # Dueling architecture
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

    def reset_noise(self):
        """Reset noise in noisy layers."""
        if self.use_noisy:
            for module in self.modules():
                if isinstance(module, NoisyLinear):
                    module.reset_noise()

    def get_action(
        self,
        state: torch.Tensor,
        valid_actions: Optional[torch.Tensor] = None,
        epsilon: float = 0.0,
    ) -> Tuple[int, torch.Tensor]:
        """
        Get action using epsilon-greedy (or noisy exploration if use_noisy).

        Args:
            state: Input state tensor
            valid_actions: Boolean mask of valid actions
            epsilon: Exploration rate (only used if not use_noisy)

        Returns:
            Tuple of (action, q_values)
        """
        with torch.no_grad():
            q_values = self.forward(state)

            # Mask invalid actions
            if valid_actions is not None:
                q_values = q_values.clone()
                q_values[~valid_actions] = float("-inf")

            # Epsilon-greedy (only if not using noisy networks)
            if not self.use_noisy and torch.rand(1).item() < epsilon:
                if valid_actions is not None:
                    valid_indices = torch.where(valid_actions[0])[0]
                    action = valid_indices[torch.randint(len(valid_indices), (1,))].item()
                else:
                    action = torch.randint(self.num_actions, (1,)).item()
            else:
                action = q_values.argmax(dim=1).item()

            return action, q_values


class CNNDuelingDQNSmall(CNNDuelingDQN):
    """Smaller version of CNNDuelingDQN for faster training."""

    def __init__(self, input_channels: int = 18, num_actions: int = 4):
        super().__init__(
            input_channels=input_channels,
            num_actions=num_actions,
            hidden_dim=128,
            num_residual_blocks=2,
            use_noisy=True,
        )


class CNNDuelingDQNLarge(CNNDuelingDQN):
    """Larger version of CNNDuelingDQN for maximum performance."""

    def __init__(self, input_channels: int = 18, num_actions: int = 4):
        super().__init__(
            input_channels=input_channels,
            num_actions=num_actions,
            hidden_dim=512,
            num_residual_blocks=5,
            use_noisy=True,
        )
