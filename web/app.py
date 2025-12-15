"""
FastAPI Backend for 2048 AI Web Application

Features:
- Play against AI
- Watch AI play
- Real-time game state via WebSocket
- Model loading and inference
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import torch

from game.env import Game2048Env
from agents.ddqn import DDQNAgent


# Global state
class AppState:
    agent: Optional[DDQNAgent] = None
    model_loaded: bool = False
    model_info: Dict[str, Any] = {}


app_state = AppState()


# Pydantic models
class GameState(BaseModel):
    board: List[List[int]]
    score: int
    max_tile: int
    game_over: bool
    valid_actions: List[bool]


class MoveRequest(BaseModel):
    action: int  # 0=Up, 1=Right, 2=Down, 3=Left


class MoveResponse(BaseModel):
    board: List[List[int]]
    score: int
    max_tile: int
    reward: float
    game_over: bool
    valid_actions: List[bool]


class AIRecommendation(BaseModel):
    action: int
    action_name: str
    q_values: List[float]
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    load_model()
    yield


app = FastAPI(
    title="2048 AI",
    description="Play 2048 against a trained DDQN AI",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve static files
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


def load_model(model_path: Optional[str] = None):
    """Load the trained model."""
    if model_path is None:
        # Look for best model in common locations
        search_paths = [
            Path("logs") / "checkpoints" / "best",
            Path("checkpoints") / "best",
            Path("models") / "best",
        ]

        for path in search_paths:
            if (path / "online_net.pt").exists():
                model_path = str(path)
                break

    if model_path and Path(model_path).exists():
        try:
            app_state.agent = DDQNAgent.load(model_path, device="cpu")
            app_state.agent.set_eval_mode()
            app_state.model_loaded = True
            app_state.model_info = {
                "path": model_path,
                "architecture": app_state.agent.architecture_name,
                "episodes_trained": app_state.agent.episodes,
            }
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            app_state.model_loaded = False
    else:
        print("No trained model found. AI features will use random actions.")
        app_state.model_loaded = False


# Game session management
class GameSession:
    def __init__(self):
        self.env = Game2048Env(obs_mode="onehot")
        self.state, self.info = self.env.reset()
        self.history: List[Dict] = []

    def get_game_state(self) -> GameState:
        return GameState(
            board=self.env.board.tolist(),
            score=self.info["score"],
            max_tile=self.info["max_tile"],
            game_over=self.env._is_game_over(),
            valid_actions=self.env.get_valid_actions().tolist(),
        )

    def make_move(self, action: int) -> MoveResponse:
        if action not in range(4):
            raise ValueError(f"Invalid action: {action}")

        self.state, reward, terminated, truncated, self.info = self.env.step(action)
        done = terminated or truncated

        # Record history
        self.history.append({
            "action": action,
            "reward": reward,
            "score": self.info["score"],
            "board": self.env.board.tolist(),
        })

        return MoveResponse(
            board=self.env.board.tolist(),
            score=self.info["score"],
            max_tile=self.info["max_tile"],
            reward=float(reward),
            game_over=done,
            valid_actions=self.env.get_valid_actions().tolist(),
        )

    def reset(self) -> GameState:
        self.state, self.info = self.env.reset()
        self.history = []
        return self.get_game_state()

    def get_ai_recommendation(self) -> AIRecommendation:
        action_names = ["Up", "Right", "Down", "Left"]

        if app_state.model_loaded:
            q_values = app_state.agent.get_q_values(self.state)
            valid_actions = self.env.get_valid_actions()

            # Mask invalid actions
            masked_q = np.where(valid_actions, q_values, float("-inf"))
            action = int(np.argmax(masked_q))

            # Calculate confidence (softmax over valid actions)
            valid_q = q_values[valid_actions]
            exp_q = np.exp(valid_q - valid_q.max())
            probs = exp_q / exp_q.sum()
            confidence = float(probs.max())
        else:
            # Random action if no model
            valid_actions = self.env.get_valid_actions()
            valid_indices = np.where(valid_actions)[0]
            action = int(np.random.choice(valid_indices))
            q_values = np.zeros(4)
            confidence = 1.0 / len(valid_indices)

        return AIRecommendation(
            action=action,
            action_name=action_names[action],
            q_values=q_values.tolist(),
            confidence=confidence,
        )


# Store active game sessions
sessions: Dict[str, GameSession] = {}


def get_or_create_session(session_id: str) -> GameSession:
    if session_id not in sessions:
        sessions[session_id] = GameSession()
    return sessions[session_id]


# Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main game page."""
    index_path = static_path / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse(content="<h1>2048 AI</h1><p>Static files not found.</p>")


@app.get("/api/status")
async def get_status():
    """Get API status and model info."""
    return {
        "status": "ok",
        "model_loaded": app_state.model_loaded,
        "model_info": app_state.model_info,
    }


@app.post("/api/game/new")
async def new_game(session_id: str = "default") -> GameState:
    """Start a new game."""
    sessions[session_id] = GameSession()
    return sessions[session_id].get_game_state()


@app.get("/api/game/state")
async def get_state(session_id: str = "default") -> GameState:
    """Get current game state."""
    session = get_or_create_session(session_id)
    return session.get_game_state()


@app.post("/api/game/move")
async def make_move(move: MoveRequest, session_id: str = "default") -> MoveResponse:
    """Make a move in the game."""
    session = get_or_create_session(session_id)

    # Check if move is valid
    valid_actions = session.env.get_valid_actions()
    if not valid_actions[move.action]:
        raise HTTPException(status_code=400, detail="Invalid move")

    return session.make_move(move.action)


@app.get("/api/game/ai-recommend")
async def get_ai_recommendation(session_id: str = "default") -> AIRecommendation:
    """Get AI's recommended move."""
    session = get_or_create_session(session_id)
    return session.get_ai_recommendation()


@app.post("/api/game/ai-move")
async def ai_move(session_id: str = "default") -> MoveResponse:
    """Let AI make a move."""
    session = get_or_create_session(session_id)

    if session.env._is_game_over():
        raise HTTPException(status_code=400, detail="Game is over")

    recommendation = session.get_ai_recommendation()
    return session.make_move(recommendation.action)


@app.websocket("/ws/game/{session_id}")
async def websocket_game(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time game updates."""
    await websocket.accept()

    session = get_or_create_session(session_id)

    try:
        # Send initial state
        await websocket.send_json({
            "type": "state",
            "data": session.get_game_state().model_dump(),
        })

        while True:
            # Receive message
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "move":
                action = data.get("action")
                if action is not None and session.env.get_valid_actions()[action]:
                    response = session.make_move(action)
                    await websocket.send_json({
                        "type": "move_result",
                        "data": response.model_dump(),
                    })
                else:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid move",
                    })

            elif msg_type == "ai_recommend":
                recommendation = session.get_ai_recommendation()
                await websocket.send_json({
                    "type": "ai_recommendation",
                    "data": recommendation.model_dump(),
                })

            elif msg_type == "ai_move":
                if not session.env._is_game_over():
                    recommendation = session.get_ai_recommendation()
                    response = session.make_move(recommendation.action)
                    await websocket.send_json({
                        "type": "ai_move_result",
                        "data": {
                            **response.model_dump(),
                            "ai_action": recommendation.action,
                            "ai_action_name": recommendation.action_name,
                        },
                    })

            elif msg_type == "ai_play":
                # AI plays continuously until game over
                delay = data.get("delay", 200) / 1000  # Convert ms to seconds

                while not session.env._is_game_over():
                    recommendation = session.get_ai_recommendation()
                    response = session.make_move(recommendation.action)
                    await websocket.send_json({
                        "type": "ai_move_result",
                        "data": {
                            **response.model_dump(),
                            "ai_action": recommendation.action,
                            "ai_action_name": recommendation.action_name,
                        },
                    })
                    await asyncio.sleep(delay)

                await websocket.send_json({
                    "type": "game_over",
                    "data": session.get_game_state().model_dump(),
                })

            elif msg_type == "reset":
                state = session.reset()
                await websocket.send_json({
                    "type": "state",
                    "data": state.model_dump(),
                })

            elif msg_type == "get_state":
                await websocket.send_json({
                    "type": "state",
                    "data": session.get_game_state().model_dump(),
                })

    except WebSocketDisconnect:
        if session_id in sessions:
            del sessions[session_id]


@app.post("/api/model/load")
async def load_model_endpoint(path: str):
    """Load a model from the specified path."""
    load_model(path)
    return {
        "success": app_state.model_loaded,
        "model_info": app_state.model_info,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
