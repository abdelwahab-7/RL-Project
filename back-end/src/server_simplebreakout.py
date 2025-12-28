import eventlet
eventlet.monkey_patch()

import sys
import os
import numpy as np
import torch
import random
from flask import Flask
from flask_socketio import SocketIO

# --- IMPORTS ---
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils')) 
sys.path.append(os.path.dirname(__file__)) # For MC.py / TD.py

from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# --- GAME CONSTANTS ---
WIDTH = 1.0   
HEIGHT = 1.0  
PADDLE_W = 0.2
BALL_R = 0.02
PADDLE_SPEED = 0.04

# --- DISCRETIZATION SETTINGS (For MC/TD) ---
# We bin the 5D state space: [BallX, BallY, VX, VY, PaddleX]
# Bins: 6 * 6 * 2 * 2 * 6 = 864 States. Small enough for fast learning.
POS_BINS = np.linspace(0, 1.0, 6)
NUM_STATES = 7 * 7 * 2 * 2 * 7 # Safety buffer

# Global Variables
agent = None
is_running = False
game_state = {}
current_algo = "DQN"

# --- STATS ---
reward_history = []
loss_history = []
reward_params = {
    'brick_reward': 1.0,
    'paddle_reward': 0.1,
    'death_penalty': -10.0,
    'win_reward': 100.0
}

# --- MOCK ENV FOR TABULAR AGENTS ---
class MockEnv:
    def __init__(self):
        self.S = NUM_STATES
        self.A = 3 # Left, Stay, Right
        self.actions = [0, 1, 2]

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to Breakout Server")

@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    reward_params['brick_reward'] = float(data.get('brick', 1.0))
    reward_params['paddle_reward'] = float(data.get('paddle', 0.1))
    reward_params['death_penalty'] = float(data.get('death', -10.0))
    print(f"🎛️ Rewards Updated: {reward_params}")

def reset_game():
    bricks = []
    rows = 5
    cols = 8
    brick_w = WIDTH / cols
    brick_h = 0.05
    for r in range(rows):
        for c in range(cols):
            bricks.append({
                'x': c * brick_w, 'y': (r * brick_h) + 0.1, 
                'w': brick_w, 'h': brick_h, 'active': True
            })
            
    return {
        'paddle_x': 0.5 - (PADDLE_W / 2),
        'ball_x': 0.5, 'ball_y': 0.6,
        'ball_vx': random.choice([-0.02, 0.02, -0.01, 0.01]),
        'ball_vy': 0.03, 
        'bricks': bricks, 'score': 0
    }

@socketio.on('start_sim')
def handle_start(data):
    global is_running, agent, game_state, reward_history, loss_history, current_algo
    if is_running: return

    is_running = True
    reward_history = []
    loss_history = []
    
    current_algo = data.get('algo', 'DQN')
    print(f"🚀 Starting Breakout with Brain: {current_algo}")
    
    # Initialize Agent
    mock_env = MockEnv()
    
    if current_algo == 'DQN':
        agent = DQN(state_dim=5, action_dim=3, lr=0.001)
    elif 'MC' in current_algo:
        agent = MC(mock_env, epsilon=0.1, gamma=0.99)
    elif 'TD' in current_algo:
        agent = TD(mock_env, epsilon=0.1, gamma=0.99, alpha=0.1)
    
    game_state = reset_game()
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# --- HELPER: Turn 5D State into 1D Index ---
def get_discrete_state(gs):
    # Dimensions
    b_x = np.digitize(gs['ball_x'], POS_BINS)
    b_y = np.digitize(gs['ball_y'], POS_BINS)
    p_x = np.digitize(gs['paddle_x'], POS_BINS)
    
    # Velocities (Just check sign)
    v_x = 0 if gs['ball_vx'] < 0 else 1
    v_y = 0 if gs['ball_vy'] < 0 else 1
    
    # Flatten: index = b_x + (b_y * 7) + (p_x * 49) + (v_x * 343) + (v_y * 686)
    return b_x + (b_y * 7) + (p_x * 49) + (v_x * 343) + (v_y * 686)

def run_training_loop():
    global is_running, agent, game_state, reward_history, loss_history, current_algo
    print("--- 🧱 Breakout Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99 
    
    current_episode_trace = []

    while is_running:
        score = 0
        game_state = reset_game()
        current_episode_trace = []
        
        # Initial State
        raw_state = [
            game_state['ball_x'], game_state['ball_y'], 
            game_state['ball_vx'], game_state['ball_vy'], 
            game_state['paddle_x']
        ]
        
        if current_algo == 'DQN':
            state_input = torch.tensor(raw_state, dtype=torch.float)
        else:
            state_input = get_discrete_state(game_state)
        
        while True:
            socketio.sleep(0.01) # Game Loop Speed
            
            # 1. Action
            if current_algo == 'DQN':
                action = agent.get_action(state_input, epsilon)
            else:
                action = agent.choose_action(state_input)
            
            # 2. Physics Update
            reward = 0.0
            done = False
            
            # Move Paddle (0: Left, 1: Stay, 2: Right)
            if action == 0: 
                game_state['paddle_x'] = max(0, game_state['paddle_x'] - PADDLE_SPEED)
            elif action == 2: 
                game_state['paddle_x'] = min(WIDTH - PADDLE_W, game_state['paddle_x'] + PADDLE_SPEED)
                
            # Move Ball
            game_state['ball_x'] += game_state['ball_vx']
            game_state['ball_y'] += game_state['ball_vy']
            
            # Wall Collisions
            if game_state['ball_x'] <= 0 or game_state['ball_x'] >= WIDTH: game_state['ball_vx'] *= -1
            if game_state['ball_y'] <= 0: game_state['ball_vy'] *= -1
                
            # Paddle Collision 
            if (game_state['ball_y'] >= 0.93 and game_state['ball_y'] <= 0.98):
                center = game_state['paddle_x'] + (PADDLE_W / 2)
                if abs(game_state['ball_x'] - center) < (PADDLE_W / 2 + BALL_R):
                    game_state['ball_vy'] *= -1 
                    game_state['ball_y'] = 0.92 
                    reward = reward_params['paddle_reward']
            
            # Brick Collision
            active_bricks = 0
            for b in game_state['bricks']:
                if b['active']:
                    active_bricks += 1
                    if (game_state['ball_x'] > b['x'] and game_state['ball_x'] < b['x'] + b['w'] and
                        game_state['ball_y'] > b['y'] and game_state['ball_y'] < b['y'] + b['h']):
                        b['active'] = False
                        game_state['ball_vy'] *= -1
                        reward = reward_params['brick_reward']
                        break 
            
            # Death / Win
            if game_state['ball_y'] > 1.0:
                reward = reward_params['death_penalty']
                done = True
            elif active_bricks == 0:
                reward = reward_params['win_reward']
                done = True

            score += reward
            
            # 3. Next State
            raw_next_state = [
                game_state['ball_x'], game_state['ball_y'], 
                game_state['ball_vx'], game_state['ball_vy'], 
                game_state['paddle_x']
            ]
            
            # 4. Store & Train
            if current_algo == 'DQN':
                next_input = torch.tensor(raw_next_state, dtype=torch.float)
                agent.memory.insert((raw_state, action, reward, raw_next_state, 1.0 if done else 0.0))
                loss = agent.train()
                if loss is not None:
                    val = loss.item() if hasattr(loss, 'item') else loss
                    loss_history.append(val)
                    if len(loss_history) > 200: loss_history.pop(0)
                
                if total_steps % 1000 == 0: agent.update_target_network()
                state_input = next_input
                raw_state = raw_next_state

            else:
                # MC/TD Storage
                next_discrete = get_discrete_state(game_state)
                current_episode_trace.append((state_input, action, reward))
                state_input = next_discrete

            # 5. Send to Frontend
            socketio.emit('render_frame', {
                'paddle_x': game_state['paddle_x'],
                'ball': {'x': game_state['ball_x'], 'y': game_state['ball_y']},
                'bricks': [b for b in game_state['bricks'] if b['active']]
            })

            total_steps += 1
            if done:
                if current_algo == 'MC_FIRST': agent.first_visit_control(current_episode_trace)
                elif current_algo == 'MC_EVERY': agent.every_visit_control(current_episode_trace)
                elif current_algo == 'TD_SARSA': agent.TD0_control_SARSA(current_episode_trace)
                elif current_algo == 'TD_QLEARNING': agent.TD0_control_QLearning(current_episode_trace)
                break
        
        if current_algo == 'DQN' and epsilon > epsilon_min: epsilon *= epsilon_decay
            
        episode_count += 1
        reward_history.append(score)
        
        try:
            # For Breakout, visualizing the Q-Table is hard (5D space).
            # We just send score history for MC/TD.
            if current_algo == 'DQN':
                dashboard_img = generate_dashboard('breakout', reward_history[-100:], loss_history[-200:], agent)
            else:
                agent.Q = agent.q
                dashboard_img = generate_dashboard('breakout', reward_history[-100:], [], None)
                del agent.Q
                
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")

        socketio.emit('update_stats', {'episode': episode_count, 'score': round(score, 1)})

if __name__ == '__main__':
    print("🧱 Breakout Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
