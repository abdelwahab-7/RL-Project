import eventlet
eventlet.monkey_patch()

import sys
import os
import numpy as np
import torch
import random
from flask import Flask
from flask_socketio import SocketIO

# --- PATH FIX ---
# Ensure these point to the correct folders relative to this file
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils')) 

from DQN.DQN_master import DQN 
from utils.visualizer import generate_dashboard 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# --- GAME SETTINGS ---
WIDTH = 1.0   
HEIGHT = 1.0  
PADDLE_W = 0.2
BALL_R = 0.02
PADDLE_SPEED = 0.04
BALL_SPEED = 0.03

# Global Variables
agent = None
is_running = False
game_state = {}

# --- STATS CONTAINERS ---
reward_history = []
loss_history = []

def reset_game():
    bricks = []
    rows = 5
    cols = 8
    brick_w = WIDTH / cols
    brick_h = 0.05
    for r in range(rows):
        for c in range(cols):
            bricks.append({
                'x': c * brick_w,
                'y': (r * brick_h) + 0.1, 
                'w': brick_w,
                'h': brick_h,
                'active': True
            })
            
    return {
        'paddle_x': 0.5 - (PADDLE_W / 2),
        'ball_x': 0.5,
        'ball_y': 0.6,
        'ball_vx': random.choice([-0.02, 0.02, -0.01, 0.01]),
        'ball_vy': 0.03, 
        'bricks': bricks,
        'score': 0
    }

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to Breakout Server")

@socketio.on('start_sim')
def handle_start():
    global is_running, agent, game_state, reward_history, loss_history
    if is_running: return

    is_running = True
    reward_history = [] # Reset stats
    loss_history = []
    
    # Initialize DQN Agent
    agent = DQN(state_dim=5, action_dim=3, lr=0.001)
    
    game_state = reset_game()
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_training_loop():
    global is_running, agent, game_state, reward_history, loss_history
    print("--- 🧱 Breakout Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99 

    while is_running:
        score = 0
        state = [
            game_state['ball_x'], game_state['ball_y'], 
            game_state['ball_vx'], game_state['ball_vy'], 
            game_state['paddle_x']
        ]
        
        while True:
            socketio.sleep(0.01) # Game Loop Speed
            
            # 1. AI Action
            state_tensor = torch.tensor(state, dtype=torch.float)
            action = agent.get_action(state_tensor, epsilon)
            
            # 2. Physics Update
            reward = 0.0
            done = False
            
            # Move Paddle
            if action == 0: 
                game_state['paddle_x'] = max(0, game_state['paddle_x'] - PADDLE_SPEED)
            elif action == 2: 
                game_state['paddle_x'] = min(WIDTH - PADDLE_W, game_state['paddle_x'] + PADDLE_SPEED)
                
            # Move Ball
            game_state['ball_x'] += game_state['ball_vx']
            game_state['ball_y'] += game_state['ball_vy']
            
            # Wall Collisions
            if game_state['ball_x'] <= 0 or game_state['ball_x'] >= WIDTH:
                game_state['ball_vx'] *= -1
            if game_state['ball_y'] <= 0: 
                game_state['ball_vy'] *= -1
                
            # Paddle Collision 
            if (game_state['ball_y'] >= 0.93 and game_state['ball_y'] <= 0.98):
                center_paddle = game_state['paddle_x'] + (PADDLE_W / 2)
                if abs(game_state['ball_x'] - center_paddle) < (PADDLE_W / 2 + BALL_R):
                    game_state['ball_vy'] *= -1 
                    game_state['ball_y'] = 0.92 
                    reward = 0.1 
            
            # Brick Collision
            active_bricks_count = 0
            for b in game_state['bricks']:
                if b['active']:
                    active_bricks_count += 1
                    if (game_state['ball_x'] > b['x'] and game_state['ball_x'] < b['x'] + b['w'] and
                        game_state['ball_y'] > b['y'] and game_state['ball_y'] < b['y'] + b['h']):
                        b['active'] = False
                        game_state['ball_vy'] *= -1
                        reward = 1.0 
                        break 
            
            # Death
            if game_state['ball_y'] > 1.0:
                reward = -10.0
                done = True
                
            # Win
            if active_bricks_count == 0:
                reward = 100.0
                done = True

            score += reward
            
            # 3. Next State
            next_state = [
                game_state['ball_x'], game_state['ball_y'], 
                game_state['ball_vx'], game_state['ball_vy'], 
                game_state['paddle_x']
            ]
            
            # 4. Train
            agent.memory.insert((state, action, reward, next_state, 1.0 if done else 0.0))
            loss = agent.train()
            
            # --- TRACK LOSS ---
            if loss is not None:
                val = loss.item() if hasattr(loss, 'item') else loss
                loss_history.append(val)
                if len(loss_history) > 500: loss_history.pop(0)

            if total_steps % 1000 == 0:
                agent.update_target_network()
            
            # 5. Send to Frontend
            socketio.emit('render_frame', {
                'paddle_x': game_state['paddle_x'],
                'ball': {'x': game_state['ball_x'], 'y': game_state['ball_y']},
                'bricks': [b for b in game_state['bricks'] if b['active']]
            })

            state = next_state
            total_steps += 1
            
            if done:
                break
        
        # --- END OF EPISODE ---
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        reward_history.append(score)
        
        # --- GENERATE DASHBOARD ---
        try:
            # We pass 'agent' here so the visualizer can draw the Q-Value Heatmap
            dashboard_img = generate_dashboard(reward_history[-100:], loss_history[-200:], agent)
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")
            import traceback
            traceback.print_exc()

        game_state = reset_game() 
        socketio.emit('update_stats', {'episode': episode_count, 'score': round(score, 1)})
        print(f"Episode: {episode_count} | Score: {round(score, 1)}")

if __name__ == '__main__':
    print("🧱 Breakout Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
