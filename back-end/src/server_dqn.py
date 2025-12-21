import eventlet
eventlet.monkey_patch()

import sys
import os
from flask import Flask
from flask_socketio import SocketIO
import numpy as np
import torch

# --- PATH FIX ---
# This line tells Python to look inside the 'DQN' folder for imports too.
# This prevents "ModuleNotFoundError: No module named 'Std_QN'"
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))

# --- IMPORTS ---
from environments.GridWorld import GridWorld
# Now we import from the subfolder 'DQN'
from DQN.DQN_master import DQN 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent
    if is_running: return

    is_running = True
    
    # 1. Instantiate Environment
    env = GridWorld(N=5, M=5)
    
    # 2. Instantiate DQN Agent
    # State dim is 2 (x, y), Action dim is 4 (Up, Down, Left, Right)
    agent = DQN(state_dim=2, action_dim=4, lr=0.001)

    # 3. Send Map
    socketio.emit('map_data', {'grid': env.get_grid_layout()})
    
    # 4. Start Loop
    socketio.start_background_task(run_dqn_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# --- HELPER: Convert Grid Index to Normalized Tensor ---
def get_state_tensor(state_idx, N, M):
    y, x = divmod(state_idx, M)
    # Normalize coordinates to [0, 1] for easier Neural Net learning
    x_norm = x / (M - 1)
    y_norm = y / (N - 1)
    return torch.tensor([x_norm, y_norm], dtype=torch.float)

def run_dqn_loop():
    global is_running, env, agent
    print("--- 🧠 Deep Q-Network Loop Started ---")
    
    episode_count = 0
    total_steps = 0
    
    # Epsilon Decay params (Exploration vs Exploitation)
    epsilon = 1.0
    epsilon_min = 0.1
    epsilon_decay = 0.995

    while is_running:
        state_idx = env.reset()
        state_tensor = get_state_tensor(state_idx, env.N, env.M)
        
        step_in_ep = 0
        
        while True:
            socketio.sleep(0.01) # Fast animation
            
            # 1. Get Action 
            # The agent handles moving the tensor to the GPU
            action = agent.get_action(state_tensor, epsilon)
            
            # 2. Step
            next_state_idx, reward, done = env.step(action)
            next_state_tensor = get_state_tensor(next_state_idx, env.N, env.M)
            
            # 3. Store in Replay Buffer
            # We use 'insert' because that's what you named it in Replay_buffer.py
            term_flag = 1.0 if done else 0.0
            
            agent.memory.insert((
                [state_tensor[0].item(), state_tensor[1].item()], # State
                action,
                reward / 10.0, # Scale reward
                [next_state_tensor[0].item(), next_state_tensor[1].item()], # Next State
                term_flag
            ))
            
            # 4. Train (Gradient Descent)
            agent.train()
            
            # 5. Sync Target Network occasionally (every 200 steps)
            if total_steps % 200 == 0:
                agent.update_target_network()
            
            # 6. Visualize
            next_y, next_x = divmod(next_state_idx, env.M)
            socketio.emit('agent_move', {'x': next_x, 'y': next_y})
            
            state_idx = next_state_idx
            state_tensor = next_state_tensor
            step_in_ep += 1
            total_steps += 1
            
            if done or step_in_ep > 50:
                break
        
        # Decay Epsilon
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        
        # Send Stats every 5 episodes (to save performance)
        if episode_count % 5 == 0:
            send_dqn_stats(episode_count)

def send_dqn_stats(episode_count):
    value_grid = []
    policy_grid = []
    
    for r in range(env.N):
        v_row = []
        p_row = []
        for c in range(env.M):
            idx = r * env.M + c
            current_pos = (c, r)
            
            if current_pos in env.traps:
                v_row.append(0)
                p_row.append("")
            elif current_pos == env.goal_pos:
                v_row.append(100)
                p_row.append("G")
            else:
                # ASK THE NETWORK
                # We want to know what the brain thinks of every square
                s_tensor = get_state_tensor(idx, env.N, env.M)
                
                with torch.no_grad():
                    # Manually move to GPU for this query
                    s_gpu = s_tensor.to(agent.device)
                    q_values = agent.policy_QN(s_gpu)
                    max_q = q_values.max().item()
                    best_a = q_values.argmax().item()
                
                v_row.append(round(max_q * 10, 2)) 
                p_row.append(env.action_names[best_a])
        
        value_grid.append(v_row)
        policy_grid.append(p_row)

    socketio.emit('update_stats', {
        'values': value_grid, 
        'policy': policy_grid,
        'episode': episode_count
    })

if __name__ == '__main__':
    print("🔥 DQN Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
