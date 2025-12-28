import eventlet
eventlet.monkey_patch()

import sys
import os
import gymnasium as gym
import numpy as np
import torch
from flask import Flask
from flask_socketio import SocketIO

# --- PATH FIX ---
# Add paths for DQN and Utils
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils')) # <--- Add Utils Path

# --- IMPORTS ---
from DQN.DQN_master import DQN 
from utils.visualizer import generate_dashboard # <--- Import Visualizer

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False

# --- STATS CONTAINERS ---
reward_history = []
loss_history = []

# --- DYNAMIC REWARD WEIGHTS ---
reward_params = {
    'angle_weight': 1.0,   # How much we care about being vertical
    'pos_weight': 1.0,     # How much we care about being in center
    'fail_penalty': -10.0  # Punishment for dying
}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to CartPole Server")

@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    reward_params['angle_weight'] = float(data['angle'])
    reward_params['pos_weight'] = float(data['pos'])
    reward_params['fail_penalty'] = float(data['fail'])
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent, reward_history, loss_history
    if is_running: return

    is_running = True
    reward_history = [] # Reset stats
    loss_history = []
    
    env = gym.make("CartPole-v1")
    agent = DQN(state_dim=4, action_dim=2, lr=0.0005)
    
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_training_loop():
    global is_running, env, agent, reward_params, reward_history, loss_history
    print("--- ⚖️ CartPole Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99

    while is_running:
        state, info = env.reset()
        score = 0
        
        while True:
            socketio.sleep(0.02)
            
            # 1. Prepare State
            state_tensor = torch.tensor(state, dtype=torch.float)
            
            # 2. Get Action
            action = agent.get_action(state_tensor, epsilon)
            
            # 3. Step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 4. Send Data
            socketio.emit('render_frame', {'x': float(state[0]), 'theta': float(state[2])})
            
            # --- CUSTOM REWARD CALCULATION ---
            x, x_dot, theta, theta_dot = next_state
            
            # Calculate how perfect the angle is (0.0 to 1.0)
            angle_limit = env.unwrapped.theta_threshold_radians
            angle_score = (angle_limit - abs(theta)) / angle_limit
            
            # Calculate how centered the cart is (0.0 to 1.0)
            pos_limit = env.unwrapped.x_threshold
            pos_score = (pos_limit - abs(x)) / pos_limit
            
            # Apply USER WEIGHTS
            r = (angle_score * reward_params['angle_weight']) + \
                (pos_score * reward_params['pos_weight'])
            
            if done: 
                r = reward_params['fail_penalty']
            
            # 5. Store & Train
            next_state_tensor = torch.tensor(next_state, dtype=torch.float)
            agent.memory.insert((state, action, r, next_state, 1.0 if done else 0.0))
            loss = agent.train()
            
            # --- TRACK LOSS ---
            if loss is not None:
                val = loss.item() if hasattr(loss, 'item') else loss
                loss_history.append(val)
                if len(loss_history) > 500: loss_history.pop(0)
            
            if total_steps % 500 == 0:
                agent.update_target_network()
            
            state = next_state
            score += 1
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
            # We tell it: "This is cartpole" so it draws the Phase Portrait
            dashboard_img = generate_dashboard('cartpole', reward_history[-100:], loss_history[-200:], agent)
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")
            
        socketio.emit('update_stats', {'episode': episode_count, 'score': score})

if __name__ == '__main__':
    print("🔥 CartPole Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
