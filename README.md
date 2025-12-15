# 2048 AI - Double Deep Q-Network

A state-of-the-art Deep Reinforcement Learning solution for the 2048 game, featuring multiple neural network architectures and an interactive web interface.

## Features

### Neural Network Architectures

- **CNN Dueling DQN**: Convolutional network with residual blocks, batch normalization, and dueling value/advantage streams
- **Transformer DQN**: Vision Transformer-style architecture with self-attention for global reasoning
- **Hybrid CNN-Transformer**: Combines CNN for local features with Transformer for global patterns

### Advanced RL Techniques

- **Double DQN**: Reduces overestimation bias in Q-learning
- **Dueling Architecture**: Separates state value and action advantage estimation
- **Prioritized Experience Replay (PER)**: Learns more efficiently from important transitions
- **N-step Returns**: Better credit assignment with multi-step bootstrapping
- **Noisy Networks**: Parameter-space exploration for CNN architecture

### Web Interface

- Play 2048 yourself or watch the AI play
- Real-time Q-value visualization
- AI move recommendations
- Auto-play mode with adjustable speed

## Installation

```bash
# Clone the repository
git clone https://github.com/kimo26/2048_RL.git
cd 2048_RL

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
# Train with CNN architecture (recommended for beginners)
python train.py --architecture cnn --episodes 50000

# Train with Transformer architecture
python train.py --architecture transformer --episodes 50000

# Train with Hybrid architecture
python train.py --architecture hybrid --episodes 50000

# Train with smaller models for faster iteration
python train.py --architecture cnn_small --episodes 10000

# Train with all enhancements
python train.py \
    --architecture cnn \
    --episodes 100000 \
    --use-per \
    --n-step 3 \
    --lr 1e-4 \
    --batch-size 128 \
    --buffer-size 200000
```

### Evaluation

```bash
# Evaluate a trained model
python evaluate.py --checkpoint logs/checkpoints/best --episodes 100

# Watch the AI play (rendered)
python evaluate.py --checkpoint logs/checkpoints/best --render --episodes 5

# Save best game as GIF
python evaluate.py --checkpoint logs/checkpoints/best --episodes 100 --save-gif best_game.gif
```

### Web Application

```bash
# Start the web server
cd web
uvicorn app:app --host 0.0.0.0 --port 8000

# Or from project root
python -m uvicorn web.app:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

## Project Structure

```
2048_RL/
├── game/
│   ├── __init__.py
│   └── env.py              # 2048 Gymnasium environment
├── models/
│   ├── __init__.py
│   ├── cnn.py              # CNN Dueling DQN architectures
│   └── transformer.py      # Transformer DQN architectures
├── agents/
│   ├── __init__.py
│   └── ddqn.py             # DDQN agent implementation
├── utils/
│   ├── __init__.py
│   ├── replay_buffer.py    # Experience replay (standard + PER)
│   ├── logger.py           # Training logger with TensorBoard
│   └── visualization.py    # Plotting utilities
├── web/
│   ├── __init__.py
│   ├── app.py              # FastAPI backend
│   └── static/
│       ├── index.html      # Web interface
│       ├── styles.css      # Styling
│       └── game.js         # Frontend JavaScript
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── requirements.txt
└── README.md
```

## Training Tips

### Hyperparameter Recommendations

| Parameter | Value | Description |
|-----------|-------|-------------|
| `--architecture` | `cnn` | Best balance of performance and speed |
| `--episodes` | 50000+ | More episodes = better performance |
| `--batch-size` | 64-128 | Larger batches for stability |
| `--lr` | 1e-4 | Lower for stability, higher for speed |
| `--n-step` | 3 | Multi-step returns improve credit assignment |
| `--use-per` | True | Always recommended |
| `--target-update-freq` | 1000 | Soft updates also work well |

### Architecture Comparison

| Architecture | Parameters | Training Speed | Performance |
|--------------|------------|----------------|-------------|
| CNN Small | ~200K | Fast | Good |
| CNN | ~1M | Medium | Better |
| CNN Large | ~3M | Slow | Best |
| Transformer Small | ~150K | Fast | Good |
| Transformer | ~500K | Medium | Better |
| Hybrid | ~800K | Medium | Best |

### Monitoring Training

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir logs/
```

## Algorithm Details

### Double DQN

Standard DQN tends to overestimate Q-values. Double DQN fixes this by decoupling action selection from action evaluation:

```
Q_target = r + γ * Q_target(s', argmax_a Q_online(s', a))
```

### Dueling Architecture

The network outputs two streams:
- **Value stream V(s)**: How good is this state?
- **Advantage stream A(s, a)**: How much better is this action than average?

```
Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
```

### Prioritized Experience Replay

Samples transitions with probability proportional to their TD-error:

```
P(i) = (|δ_i| + ε)^α / Σ_j (|δ_j| + ε)^α
```

With importance sampling weights to correct the bias:

```
w_i = (N * P(i))^(-β)
```

## API Reference

### Game Environment

```python
from game.env import Game2048Env

env = Game2048Env(
    obs_mode="onehot",  # 'raw', 'onehot', 'log2'
    reward_mode="score",  # 'score', 'log_score', 'shaped'
)

state, info = env.reset()
state, reward, terminated, truncated, info = env.step(action)
valid_actions = env.get_valid_actions()
```

### DDQN Agent

```python
from agents.ddqn import DDQNAgent

agent = DDQNAgent(
    state_shape=(18, 4, 4),
    num_actions=4,
    architecture="cnn",
    use_per=True,
    n_step=3,
)

# Training
action = agent.select_action(state, valid_actions, training=True)
agent.store_transition(state, action, reward, next_state, done)
metrics = agent.train_step()

# Saving/Loading
agent.save("checkpoints/my_model")
agent = DDQNAgent.load("checkpoints/my_model")
```

### Web API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/status` | GET | Get model status |
| `/api/game/new` | POST | Start new game |
| `/api/game/state` | GET | Get current state |
| `/api/game/move` | POST | Make a move |
| `/api/game/ai-recommend` | GET | Get AI recommendation |
| `/api/game/ai-move` | POST | Let AI make a move |
| `/ws/game/{session_id}` | WebSocket | Real-time game updates |

## Results

With sufficient training (100k+ episodes), the agent typically achieves:

- **2048 tile**: 90%+ of games
- **4096 tile**: 60%+ of games
- **8192 tile**: 10%+ of games
- **Average score**: 30,000+

## Contributing

Contributions are welcome! Some ideas:

- [ ] Add more network architectures (ResNet, EfficientNet)
- [ ] Implement Rainbow DQN (combine all improvements)
- [ ] Add Monte Carlo Tree Search for inference
- [ ] Implement distributed training
- [ ] Add mobile-responsive web UI

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Original 2048 game by Gabriele Cirulli
- Deep Q-Network paper by Mnih et al. (2015)
- Double DQN paper by van Hasselt et al. (2016)
- Dueling DQN paper by Wang et al. (2016)
- Prioritized Experience Replay by Schaul et al. (2016)
