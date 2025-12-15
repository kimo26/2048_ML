"""
Transformer-based DQN Architecture for 2048

Features:
- Vision Transformer (ViT) style architecture adapted for 4x4 grid
- Positional embeddings for spatial awareness
- Multi-head self-attention for global reasoning
- Dueling architecture integration
- Efficient design suitable for RL training
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from einops import rearrange


class PositionalEncoding2D(nn.Module):
    """2D positional encoding for the 4x4 board."""

    def __init__(self, d_model: int, max_len: int = 16):
        super().__init__()
        # Learnable positional embeddings for each cell
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pos_embedding[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention layer."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)

        return out


class TransformerBlock(nn.Module):
    """Transformer encoder block with pre-norm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)

        self.norm2 = nn.LayerNorm(d_model)
        mlp_hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm with residual connections
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TileEmbedding(nn.Module):
    """
    Embedding layer for 2048 tiles.
    Converts tile values (0-17) into dense embeddings.
    """

    def __init__(self, num_tiles: int = 18, d_model: int = 128):
        super().__init__()
        self.tile_embed = nn.Embedding(num_tiles, d_model)

        # Additional projection for richer representations
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tile values of shape (batch, 4, 4) with values 0-17

        Returns:
            Embeddings of shape (batch, 16, d_model)
        """
        # Flatten spatial dimensions
        x = x.view(x.size(0), -1).long()  # (batch, 16)

        # Embed tiles
        embedded = self.tile_embed(x)  # (batch, 16, d_model)

        # Project for richer representation
        embedded = self.proj(embedded)

        return embedded


class TransformerDQN(nn.Module):
    """
    Transformer-based DQN for 2048.

    Architecture:
    - Tile embedding layer
    - Positional encoding
    - Transformer encoder blocks
    - Dueling value/advantage heads

    This architecture excels at capturing global patterns and relationships
    between tiles across the entire board.

    Args:
        num_tiles: Maximum number of tile types (default 18 for 0 to 2^17)
        d_model: Transformer hidden dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer blocks
        num_actions: Number of possible actions (4 for 2048)
        dropout: Dropout rate
    """

    def __init__(
        self,
        num_tiles: int = 18,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        num_actions: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.d_model = d_model

        # Tile embedding
        self.tile_embedding = TileEmbedding(num_tiles, d_model)

        # Positional encoding for 16 cells
        self.pos_encoding = PositionalEncoding2D(d_model, max_len=16)

        # CLS token for aggregated representation
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Transformer encoder
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # Dueling architecture heads
        # Value stream
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

        # Advantage stream
        self.advantage_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, num_actions),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 4, 4) with tile values 0-17
               OR shape (batch, channels, 4, 4) for one-hot encoding

        Returns:
            Q-values of shape (batch, num_actions)
        """
        # Handle different input formats
        if x.dim() == 4:
            # One-hot encoded input (batch, channels, 4, 4)
            # Convert to tile values by taking argmax
            x = x.argmax(dim=1)  # (batch, 4, 4)

        batch_size = x.size(0)

        # Embed tiles
        x = self.tile_embedding(x)  # (batch, 16, d_model)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, 17, d_model)

        # Transformer encoder
        for block in self.transformer_blocks:
            x = block(x)

        x = self.norm(x)

        # Use CLS token for final representation
        cls_output = x[:, 0]  # (batch, d_model)

        # Dueling architecture
        value = self.value_head(cls_output)
        advantage = self.advantage_head(cls_output)

        # Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

    def get_action(
        self,
        state: torch.Tensor,
        valid_actions: Optional[torch.Tensor] = None,
        epsilon: float = 0.0,
    ) -> Tuple[int, torch.Tensor]:
        """
        Get action using epsilon-greedy.

        Args:
            state: Input state tensor
            valid_actions: Boolean mask of valid actions
            epsilon: Exploration rate

        Returns:
            Tuple of (action, q_values)
        """
        with torch.no_grad():
            q_values = self.forward(state)

            # Mask invalid actions
            if valid_actions is not None:
                q_values = q_values.clone()
                q_values[~valid_actions] = float("-inf")

            # Epsilon-greedy
            if torch.rand(1).item() < epsilon:
                if valid_actions is not None:
                    valid_indices = torch.where(valid_actions[0])[0]
                    action = valid_indices[torch.randint(len(valid_indices), (1,))].item()
                else:
                    action = torch.randint(self.num_actions, (1,)).item()
            else:
                action = q_values.argmax(dim=1).item()

            return action, q_values

    def reset_noise(self):
        """Compatibility method (no-op for transformer)."""
        pass


class TransformerDQNSmall(TransformerDQN):
    """Smaller Transformer for faster training."""

    def __init__(self, num_tiles: int = 18, num_actions: int = 4):
        super().__init__(
            num_tiles=num_tiles,
            d_model=64,
            num_heads=4,
            num_layers=2,
            num_actions=num_actions,
            dropout=0.1,
        )


class TransformerDQNLarge(TransformerDQN):
    """Larger Transformer for maximum performance."""

    def __init__(self, num_tiles: int = 18, num_actions: int = 4):
        super().__init__(
            num_tiles=num_tiles,
            d_model=256,
            num_heads=8,
            num_layers=6,
            num_actions=num_actions,
            dropout=0.1,
        )


class HybridCNNTransformerDQN(nn.Module):
    """
    Hybrid architecture combining CNN for local features and
    Transformer for global reasoning.

    This is a state-of-the-art approach that leverages the strengths
    of both architectures.
    """

    def __init__(
        self,
        input_channels: int = 18,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        num_actions: int = 4,
    ):
        super().__init__()

        self.num_actions = num_actions

        # CNN for local feature extraction
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(),
        )

        # Reshape CNN output to sequence for transformer
        # Output will be (batch, 16, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding2D(d_model, max_len=16)

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Transformer for global reasoning
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # Dueling heads
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

        self.advantage_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)

        # CNN feature extraction
        features = self.cnn(x)  # (batch, d_model, 4, 4)

        # Reshape to sequence
        features = rearrange(features, "b c h w -> b (h w) c")  # (batch, 16, d_model)

        # Add positional encoding
        features = self.pos_encoding(features)

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat([cls_tokens, features], dim=1)

        # Transformer
        for block in self.transformer_blocks:
            features = block(features)

        features = self.norm(features)

        # Use CLS token
        cls_output = features[:, 0]

        # Dueling architecture
        value = self.value_head(cls_output)
        advantage = self.advantage_head(cls_output)

        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

    def get_action(
        self,
        state: torch.Tensor,
        valid_actions: Optional[torch.Tensor] = None,
        epsilon: float = 0.0,
    ) -> Tuple[int, torch.Tensor]:
        with torch.no_grad():
            q_values = self.forward(state)

            if valid_actions is not None:
                q_values = q_values.clone()
                q_values[~valid_actions] = float("-inf")

            if torch.rand(1).item() < epsilon:
                if valid_actions is not None:
                    valid_indices = torch.where(valid_actions[0])[0]
                    action = valid_indices[torch.randint(len(valid_indices), (1,))].item()
                else:
                    action = torch.randint(self.num_actions, (1,)).item()
            else:
                action = q_values.argmax(dim=1).item()

            return action, q_values

    def reset_noise(self):
        pass
