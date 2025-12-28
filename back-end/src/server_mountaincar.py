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
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils')) 

from DQN.DQN_master import DQN 
from utils.visualizer import generate_dashboard 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global Variables
env = None
agent = None
is_running = False

# --- STATS ---
reward_history = []
loss_history = []

# --- DYNAMIC REWARDS ---
reward_params = {
    'height_weight': 1.0,  
    'speed_weight': 0.0,   
    'goal_reward': 100.0,
    'time_penalty': -1.0   # <--- NEW: Default cost of living (prevents lazy agents)
}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to MountainCar Server")

@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    reward_params['height_weight'] = float(data.get('height', 0))
    reward_params['speed_weight'] = float(data.get('speed', 0))
    reward_params['goal_reward'] = float(data.get('goal', 100))
    # Update the Time Penalty from the slider
    reward_params['time_penalty'] = float(data.get('time_penalty', -1.0))
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent, reward_history, loss_history
    if is_running: return

    is_running = True
    reward_history = []
    loss_history = []
    
    env = gym.make("MountainCar-v0")
    agent = DQN(state_dim=2, action_dim=3, lr=0.001)
    
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_training_loop():
    global is_running, env, agent, reward_history, loss_history
    print("--- 🏔️ MountainCar Training Started ---")
    
    episode_count = 0
    total_steps = 0  # <--- FIXED: Initialized variable
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99 

    while is_running:
        state, info = env.reset()
        score = 0.0 # Ensure it starts as a float
        max_height = -1.2 
        
        while True:
            socketio.sleep(0.015) 
            
            # 1. Action
            state_tensor = torch.tensor(state, dtype=torch.float)
            action = agent.get_action(state_tensor, epsilon)
            
            # 2. Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 3. Custom Reward Shaping
            pos, vel = next_state
            
            height_norm = (pos + 1.2) / 1.8 
            
            # USE DYNAMIC PENALTY (Default -1.0)
            r = reward_params['time_penalty'] 
            
            r += (height_norm * reward_params['height_weight'])
            r += (abs(vel) * reward_params['speed_weight'])
            
            if pos >= 0.5: # Flag Reached
                r += reward_params['goal_reward']
                done = True 
            
            # 4. Train
            agent.memory.insert((state, action, r, next_state, 1.0 if done else 0.0))
            loss = agent.train()
            
            if loss is not None:
                val = loss.item() if hasattr(loss, 'item') else loss
                loss_history.append(val)
                if len(loss_history) > 500: loss_history.pop(0)
            
            if total_steps % 500 == 0:
                agent.update_target_network()

            # 5. Send Frame (Convert Numpy Floats to Python Floats)
            socketio.emit('render_frame', {
                'pos': float(pos), 
                'vel': float(vel)
            })

            state = next_state
            score += float(r) # <--- FIXED: Force standard float addition
            total_steps += 1
            max_height = max(max_height, pos)
            
            if done:
                break
        
        # --- END OF EPISODE ---
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        reward_history.append(score)
        
        # --- VISUALIZE ---
        try:
            dashboard_img = generate_dashboard('mountaincar', reward_history[-100:], loss_history[-200:], agent)
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")

        # Send Score (Ensuring it's a standard float)
        socketio.emit('update_stats', {
            'episode': episode_count, 
            'score': round(float(score), 1) # <--- FIXED: Explicit cast before round
        })

if __name__ == '__main__':
    print("🏔️ MountainCar Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
