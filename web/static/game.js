/**
 * 2048 AI - Game JavaScript
 * Handles game logic, UI updates, and WebSocket communication
 */

class Game2048 {
    constructor() {
        // Game state
        this.board = Array(4).fill(null).map(() => Array(4).fill(0));
        this.score = 0;
        this.bestScore = parseInt(localStorage.getItem('best2048Score') || '0');
        this.maxTile = 0;
        this.gameOver = false;
        this.validActions = [true, true, true, true];
        this.aiPlaying = false;

        // WebSocket
        this.ws = null;
        this.sessionId = this.generateSessionId();

        // DOM elements
        this.boardElement = document.getElementById('game-board');
        this.scoreElement = document.getElementById('score');
        this.bestScoreElement = document.getElementById('best-score');
        this.maxTileElement = document.getElementById('max-tile');
        this.messageElement = document.getElementById('game-message');
        this.messageText = document.getElementById('message-text');
        this.modelStatus = document.getElementById('model-status');

        // AI panel elements
        this.qValueBars = [
            document.querySelector('#q-up .q-fill'),
            document.querySelector('#q-right .q-fill'),
            document.querySelector('#q-down .q-fill'),
            document.querySelector('#q-left .q-fill')
        ];
        this.qValueNumbers = [
            document.querySelector('#q-up .q-number'),
            document.querySelector('#q-right .q-number'),
            document.querySelector('#q-down .q-number'),
            document.querySelector('#q-left .q-number')
        ];
        this.recommendationElement = document.getElementById('ai-recommendation');
        this.confidenceElement = document.getElementById('ai-confidence');

        // Speed slider
        this.speedSlider = document.getElementById('ai-speed');
        this.speedValue = document.getElementById('speed-value');
        this.aiSpeed = 200;

        // Initialize
        this.init();
    }

    generateSessionId() {
        return 'game_' + Math.random().toString(36).substr(2, 9);
    }

    init() {
        // Set up event listeners
        this.setupKeyboardControls();
        this.setupTouchControls();
        this.setupButtons();
        this.setupSpeedSlider();

        // Connect WebSocket
        this.connectWebSocket();

        // Update best score display
        this.bestScoreElement.textContent = this.bestScore;
    }

    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws/game/${this.sessionId}`;

        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            console.log('WebSocket connected');
            this.checkModelStatus();
        };

        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            this.handleWebSocketMessage(data);
        };

        this.ws.onclose = () => {
            console.log('WebSocket disconnected');
            // Reconnect after 2 seconds
            setTimeout(() => this.connectWebSocket(), 2000);
        };

        this.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
        };
    }

    handleWebSocketMessage(data) {
        switch (data.type) {
            case 'state':
            case 'move_result':
                this.updateGameState(data.data);
                break;

            case 'ai_move_result':
                this.updateGameState(data.data);
                this.highlightAIMove(data.data.ai_action);
                break;

            case 'ai_recommendation':
                this.updateAIPanel(data.data);
                break;

            case 'game_over':
                this.updateGameState(data.data);
                this.aiPlaying = false;
                this.updateAIButtons();
                break;

            case 'error':
                console.error('Game error:', data.message);
                break;
        }
    }

    updateGameState(state) {
        // Convert log2 values to actual tile values
        this.board = state.board.map(row =>
            row.map(val => val > 0 ? Math.pow(2, val) : 0)
        );
        this.score = state.score;
        this.maxTile = state.max_tile;
        this.gameOver = state.game_over;
        this.validActions = state.valid_actions;

        // Update UI
        this.renderBoard();
        this.updateScore();

        // Check game over
        if (this.gameOver) {
            this.showGameOver();
        }

        // Request AI recommendation
        if (!this.gameOver) {
            this.requestAIRecommendation();
        }
    }

    renderBoard() {
        this.boardElement.innerHTML = '';

        for (let i = 0; i < 4; i++) {
            for (let j = 0; j < 4; j++) {
                const tile = document.createElement('div');
                const value = this.board[i][j];

                tile.className = 'tile';
                if (value > 0) {
                    tile.textContent = value;
                    if (value <= 2048) {
                        tile.classList.add(`tile-${value}`);
                    } else {
                        tile.classList.add('tile-super');
                    }
                }

                this.boardElement.appendChild(tile);
            }
        }
    }

    updateScore() {
        this.scoreElement.textContent = this.score.toLocaleString();
        this.maxTileElement.textContent = this.maxTile.toLocaleString();

        if (this.score > this.bestScore) {
            this.bestScore = this.score;
            this.bestScoreElement.textContent = this.bestScore.toLocaleString();
            localStorage.setItem('best2048Score', this.bestScore.toString());
        }
    }

    showGameOver() {
        this.messageElement.classList.remove('hidden');

        if (this.maxTile >= 2048) {
            this.messageText.textContent = 'You Win! 🎉';
            this.messageElement.classList.add('won');
        } else {
            this.messageText.textContent = 'Game Over!';
            this.messageElement.classList.remove('won');
        }
    }

    hideGameOver() {
        this.messageElement.classList.add('hidden');
    }

    // Controls
    setupKeyboardControls() {
        document.addEventListener('keydown', (event) => {
            if (this.gameOver || this.aiPlaying) return;

            let action = -1;
            switch (event.key) {
                case 'ArrowUp':
                case 'w':
                case 'W':
                    action = 0;
                    break;
                case 'ArrowRight':
                case 'd':
                case 'D':
                    action = 1;
                    break;
                case 'ArrowDown':
                case 's':
                case 'S':
                    action = 2;
                    break;
                case 'ArrowLeft':
                case 'a':
                case 'A':
                    action = 3;
                    break;
            }

            if (action >= 0 && this.validActions[action]) {
                event.preventDefault();
                this.makeMove(action);
            }
        });
    }

    setupTouchControls() {
        let touchStartX = 0;
        let touchStartY = 0;

        this.boardElement.addEventListener('touchstart', (event) => {
            touchStartX = event.touches[0].clientX;
            touchStartY = event.touches[0].clientY;
        }, { passive: true });

        this.boardElement.addEventListener('touchend', (event) => {
            if (this.gameOver || this.aiPlaying) return;

            const touchEndX = event.changedTouches[0].clientX;
            const touchEndY = event.changedTouches[0].clientY;

            const dx = touchEndX - touchStartX;
            const dy = touchEndY - touchStartY;

            const minSwipe = 30;

            if (Math.abs(dx) < minSwipe && Math.abs(dy) < minSwipe) return;

            let action = -1;
            if (Math.abs(dx) > Math.abs(dy)) {
                // Horizontal swipe
                action = dx > 0 ? 1 : 3; // Right : Left
            } else {
                // Vertical swipe
                action = dy > 0 ? 2 : 0; // Down : Up
            }

            if (action >= 0 && this.validActions[action]) {
                this.makeMove(action);
            }
        }, { passive: true });
    }

    setupButtons() {
        document.getElementById('new-game-btn').addEventListener('click', () => this.newGame());
        document.getElementById('retry-btn').addEventListener('click', () => this.newGame());
        document.getElementById('ai-hint-btn').addEventListener('click', () => this.requestAIRecommendation());
        document.getElementById('ai-move-btn').addEventListener('click', () => this.makeAIMove());
        document.getElementById('ai-play-btn').addEventListener('click', () => this.startAIPlay());
        document.getElementById('stop-ai-btn').addEventListener('click', () => this.stopAIPlay());
    }

    setupSpeedSlider() {
        this.speedSlider.addEventListener('input', (event) => {
            this.aiSpeed = parseInt(event.target.value);
            this.speedValue.textContent = `${this.aiSpeed}ms`;
        });
    }

    // Game actions
    makeMove(action) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'move',
                action: action
            }));
        }
    }

    newGame() {
        this.hideGameOver();
        this.aiPlaying = false;
        this.updateAIButtons();

        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'reset' }));
        }
    }

    // AI functions
    requestAIRecommendation() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'ai_recommend' }));
        }
    }

    makeAIMove() {
        if (this.gameOver) return;

        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'ai_move' }));
        }
    }

    startAIPlay() {
        if (this.gameOver) return;

        this.aiPlaying = true;
        this.updateAIButtons();

        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'ai_play',
                delay: this.aiSpeed
            }));
        }
    }

    stopAIPlay() {
        this.aiPlaying = false;
        this.updateAIButtons();

        // Close and reconnect WebSocket to stop AI play
        if (this.ws) {
            this.ws.close();
            setTimeout(() => {
                this.sessionId = this.generateSessionId();
                this.connectWebSocket();
            }, 100);
        }
    }

    updateAIButtons() {
        const aiMoveBtn = document.getElementById('ai-move-btn');
        const aiPlayBtn = document.getElementById('ai-play-btn');
        const stopBtn = document.getElementById('stop-ai-btn');

        if (this.aiPlaying) {
            aiMoveBtn.classList.add('hidden');
            aiPlayBtn.classList.add('hidden');
            stopBtn.classList.remove('hidden');
        } else {
            aiMoveBtn.classList.remove('hidden');
            aiPlayBtn.classList.remove('hidden');
            stopBtn.classList.add('hidden');
        }
    }

    updateAIPanel(data) {
        const actionNames = ['↑ Up', '→ Right', '↓ Down', '← Left'];
        const qValues = data.q_values;
        const bestAction = data.action;

        // Normalize Q-values for display
        const validQs = qValues.filter((_, i) => this.validActions[i]);
        const minQ = Math.min(...validQs);
        const maxQ = Math.max(...validQs);
        const range = maxQ - minQ || 1;

        for (let i = 0; i < 4; i++) {
            const bar = this.qValueBars[i];
            const number = this.qValueNumbers[i];

            if (this.validActions[i]) {
                const normalized = ((qValues[i] - minQ) / range) * 100;
                bar.style.width = `${Math.max(5, normalized)}%`;
                bar.classList.remove('invalid');

                if (i === bestAction) {
                    bar.classList.add('best');
                } else {
                    bar.classList.remove('best');
                }
            } else {
                bar.style.width = '0%';
                bar.classList.add('invalid');
                bar.classList.remove('best');
            }

            number.textContent = qValues[i].toFixed(2);
        }

        // Update recommendation
        this.recommendationElement.textContent = actionNames[bestAction];
        this.confidenceElement.textContent = `(${(data.confidence * 100).toFixed(1)}% confident)`;
    }

    highlightAIMove(action) {
        const actionNames = ['↑', '→', '↓', '←'];
        console.log(`AI moved: ${actionNames[action]}`);
    }

    async checkModelStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();

            const indicator = this.modelStatus.querySelector('.status-indicator');
            const text = this.modelStatus.querySelector('span:last-child');

            if (data.model_loaded) {
                indicator.classList.remove('loading', 'error');
                text.textContent = `Model loaded: ${data.model_info.architecture}`;
            } else {
                indicator.classList.remove('loading');
                indicator.classList.add('error');
                text.textContent = 'No model loaded (using random)';
            }
        } catch (error) {
            console.error('Failed to check model status:', error);
        }
    }
}

// Initialize game when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.game = new Game2048();
});
