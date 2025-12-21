import eventlet
eventlet.monkey_patch()

import sys
import os
import gymnasium as gym
import numpy as np
import torch
from flask import Flask
from flask_socketio import SocketIO

sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
from DQN.DQN_master import DQN 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to FrozenLake Server")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent
    if is_running: return

    is_running = True
    
    # 1. Create Frozen Lake (Slippery Version!)
    # map_name="4x4" creates the standard grid
    # is_slippery=True turns on the stochastic "sliding" physics
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
    
    # 2. DQN Agent
    # State: We will convert the index (0-15) to [x, y] coordinates, so State Dim = 2
    # Actions: Left, Down, Right, Up (Size 4)
    agent = DQN(state_dim=2, action_dim=4, lr=0.001)

    # 3. Send Map Layout to Frontend (so we know where holes are)
    desc = env.unwrapped.desc.astype(str).tolist() # Converts bytes to string list
    socketio.emit('map_layout', {'grid': desc})

    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# Helper: Convert 0-15 index to normalized [x, y]
def get_coordinate_state(state_idx):
    # 4x4 Grid
    row = state_idx // 4
    col = state_idx % 4
    # Normalize to 0.0 - 1.0 range
    return [col / 3.0, row / 3.0]

def run_training_loop():
    global is_running, env, agent
    print("--- ❄️ FrozenLake Training Started ---")
    
    episode_count = 0
    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.995 

    while is_running:
        state_idx, info = env.reset()
        score = 0
        
        while True:
            socketio.sleep(0.05) # Slower so we can see the slips
            
            # 1. Prepare State (Convert Index -> Coordinates)
            state_coords = get_coordinate_state(state_idx)
            state_tensor = torch.tensor(state_coords, dtype=torch.float)
            
            # 2. Action
            action = agent.get_action(state_tensor, epsilon)
            
            # 3. Step
            next_state_idx, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 4. Visualization
            # Send (row, col) to frontend
            curr_row = state_idx // 4
            curr_col = state_idx % 4
            socketio.emit('agent_move', {'row': curr_row, 'col': curr_col})
            
            # 5. Custom Reward Shaping
            # The default environment only gives +1 at the very end.
            # We add a tiny penalty to encourage finding the shortest safe path.
            r = reward
            if not done:
                r = -0.01 # Small "time penalty"
            elif reward == 0: 
                r = -5.0 # Fell in a hole! (Penalty)
            else:
                r = 20.0 # Reached Goal (Victory)

            # 6. Store & Train
            next_coords = get_coordinate_state(next_state_idx)
            next_state_tensor = torch.tensor(next_coords, dtype=torch.float)
            
            agent.memory.insert((state_coords, action, r, next_coords, 1.0 if done else 0.0))
            agent.train()
            agent.update_target_network()
            
            state_idx = next_state_idx
            score += r
            
            if done:
                # Send the final move so we see the agent fall/win
                final_row = state_idx // 4
                final_col = state_idx % 4
                socketio.emit('agent_move', {'row': final_row, 'col': final_col})
                break
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        socketio.emit('update_stats', {'episode': episode_count, 'score': float(round(score, 2))})
        print(f"Episode: {episode_count} | Score: {round(score, 2)}")

if __name__ == '__main__':
    print("❄️ FrozenLake Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
