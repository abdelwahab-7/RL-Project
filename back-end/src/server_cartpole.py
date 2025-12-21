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
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))

# --- IMPORT YOUR AGENT ---
from DQN.DQN_master import DQN 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False

# --- NEW: Dynamic Reward Weights (Default Values) ---
reward_params = {
    'angle_weight': 1.0,   # How much we care about being vertical
    'pos_weight': 1.0,     # How much we care about being in center
    'fail_penalty': -10.0  # Punishment for dying
}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to CartPole Server")

# --- NEW: Listener for Live Updates ---
@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    # Update the global parameters with what the user sent
    reward_params['angle_weight'] = float(data['angle'])
    reward_params['pos_weight'] = float(data['pos'])
    reward_params['fail_penalty'] = float(data['fail'])
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent
    if is_running: return

    is_running = True
    env = gym.make("CartPole-v1")
    agent = DQN(state_dim=4, action_dim=2, lr=0.0005)
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_training_loop():
    global is_running, env, agent, reward_params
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
            
            # --- NEW: Use Dynamic Rewards ---
            x, x_dot, theta, theta_dot = next_state
            
            # Calculate how perfect the angle is (0.0 to 1.0)
            angle_score = (env.unwrapped.theta_threshold_radians - abs(theta)) / env.unwrapped.theta_threshold_radians
            
            # Calculate how centered the cart is (0.0 to 1.0)
            pos_score = (env.unwrapped.x_threshold - abs(x)) / env.unwrapped.x_threshold
            
            # Apply USER WEIGHTS
            r = (angle_score * reward_params['angle_weight']) + \
                (pos_score * reward_params['pos_weight'])
            
            if done: 
                r = reward_params['fail_penalty']
            
            # 5. Store & Train
            next_state_tensor = torch.tensor(next_state, dtype=torch.float)
            agent.memory.insert((state, action, r, next_state, 1.0 if done else 0.0))
            agent.train()
            
            if total_steps % 500 == 0:
                agent.update_target_network()
            
            state = next_state
            score += 1
            total_steps += 1
            
            if done:
                break
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        socketio.emit('update_stats', {'episode': episode_count, 'score': score})

if __name__ == '__main__':
    print("🔥 CartPole Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
