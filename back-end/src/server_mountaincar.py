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

# --- IMPORT AGENT ---
from DQN.DQN_master import DQN 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to MountainCar Server")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent
    if is_running: return

    is_running = True
    env = gym.make("MountainCar-v0")
    
    # MOUNTAIN CAR SPECS:
    # State: [Position, Velocity] (Size 2)
    # Actions: 0=Left, 1=Don't Move, 2=Right (Size 3)
    agent = DQN(state_dim=2, action_dim=3, lr=0.001)

    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_training_loop():
    global is_running, env, agent
    print("--- 🏔️ MountainCar Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.995 

    while is_running:
        state, info = env.reset()
        score = 0
        max_height = -1.0
        
        while True:
            # Slower animation so we can see the rocking motion
            socketio.sleep(0.01) 
            
            state_tensor = torch.tensor(state, dtype=torch.float)
            action = agent.get_action(state_tensor, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # --- VISUALIZATION DATA ---
            # We send Position (x) and Velocity (v)
            socketio.emit('render_frame', {'x': float(state[0]), 'v': float(state[1])})
            
            # --- CUSTOM REWARD SHAPING ---
            # Default reward is -1 (boring).
            # We add a reward based on HEIGHT to encourage climbing.
            # Formula: Height = sin(3 * position)
            position = next_state[0]
            velocity = next_state[1]
            
            # Reward for height (climbing up)
            height_reward = abs(position - (-0.5)) 
            
            # Reward for speed (building momentum)
            velocity_reward = abs(velocity)
            
            # Combined Reward
            r = reward + (height_reward * 10) 
            
            # Big Bonus for reaching the flag (pos >= 0.5)
            if position >= 0.5:
                r += 100.0
                print("🚩 FLAG REACHED!")

            next_state_tensor = torch.tensor(next_state, dtype=torch.float)
            agent.memory.insert((state, action, r, next_state, 1.0 if done else 0.0))
            agent.train()
            
            if total_steps % 500 == 0:
                agent.update_target_network()
            
            state = next_state
            score += r # Track shaped score
            total_steps += 1
            
            if done:
                break
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        socketio.emit('update_stats', {'episode': episode_count, 'score': float(round(score, 1))})
        print(f"Episode: {episode_count} | Epsilon: {round(epsilon, 2)}")

if __name__ == '__main__':
    print("🔥 MountainCar Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
