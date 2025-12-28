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

# Global variables
env = None
agent = None
is_running = False

# --- STATS ---
reward_history = []
loss_history = []

# --- DYNAMIC REWARDS ---
reward_params = {
    'step_penalty': -0.01, # Cost of living
    'hole_penalty': -5.0,  # Death cost
    'goal_reward': 20.0    # Victory bonus
}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to FrozenLake Server")

@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    reward_params['step_penalty'] = float(data.get('step_penalty', -0.01))
    reward_params['hole_penalty'] = float(data.get('hole_penalty', -5.0))
    reward_params['goal_reward'] = float(data.get('goal_reward', 20.0))
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start():
    global is_running, env, agent, reward_history, loss_history
    if is_running: return

    is_running = True
    reward_history = []
    loss_history = []
    
    # 1. Create Frozen Lake (Slippery!)
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
    
    # 2. DQN Agent
    # State: Normalized [row, col] coords (Dim=2)
    # Actions: Left, Down, Right, Up (Dim=4)
    agent = DQN(state_dim=2, action_dim=4, lr=0.001)

    # 3. Send Layout to Frontend
    desc = env.unwrapped.desc.astype(str).tolist() 
    socketio.emit('map_layout', {'grid': desc})

    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# Helper: Convert 0-15 index to normalized [x, y]
def get_coordinate_state(state_idx):
    row = state_idx // 4
    col = state_idx % 4
    return [col / 3.0, row / 3.0]

def run_training_loop():
    global is_running, env, agent, reward_history, loss_history, reward_params
    print("--- ❄️ FrozenLake Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.05 # Don't go too low on slippery ice!
    epsilon_decay = 0.995 

    while is_running:
        state_idx, info = env.reset()
        score = 0.0
        
        while True:
            socketio.sleep(0.05) 
            
            # 1. Prepare State
            state_coords = get_coordinate_state(state_idx)
            state_tensor = torch.tensor(state_coords, dtype=torch.float)
            
            # 2. Action
            action = agent.get_action(state_tensor, epsilon)
            
            # 3. Step
            next_state_idx, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 4. Visualization Move
            curr_row = state_idx // 4
            curr_col = state_idx % 4
            socketio.emit('agent_move', {'row': int(curr_row), 'col': int(curr_col)})
            
            # 5. Reward Shaping
            r = reward_params['step_penalty'] # Default step cost
            
            if reward == 1.0: # Built-in Goal Reward
                r = reward_params['goal_reward']
            elif done and reward == 0.0: # Fell in hole
                r = reward_params['hole_penalty']

            # 6. Store & Train
            next_coords = get_coordinate_state(next_state_idx)
            agent.memory.insert((state_coords, action, r, next_coords, 1.0 if done else 0.0))
            
            loss = agent.train()
            if loss is not None:
                val = loss.item() if hasattr(loss, 'item') else loss
                loss_history.append(val)
                if len(loss_history) > 200: loss_history.pop(0)

            if total_steps % 100 == 0:
                agent.update_target_network()
            
            state_idx = next_state_idx
            score += float(r)
            total_steps += 1
            
            if done:
                # Send final resting place
                final_row = state_idx // 4
                final_col = state_idx % 4
                socketio.emit('agent_move', {'row': int(final_row), 'col': int(final_col)})
                break
        
        # --- END OF EPISODE ---
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        episode_count += 1
        reward_history.append(score)
        
        # --- VISUALIZE ---
        try:
            # BRIDGE: Extract Q-Values from Neural Net for the Dashboard
            # The visualizer expects an 'agent.Q' dictionary. We fake it here.
            fake_q_table = {}
            with torch.no_grad():
                for i in range(16):
                    c = get_coordinate_state(i)
                    t = torch.tensor(c, dtype=torch.float).to(agent.device)
                    # Pass through Neural Net to get 4 action values
                    q_vals = agent.policy_QN(t.unsqueeze(0)).cpu().numpy()[0]
                    fake_q_table[i] = q_vals
            
            # Attach to agent temporarily so visualizer can read it
            agent.Q = fake_q_table 
            
            dashboard_img = generate_dashboard('frozenlake', reward_history[-100:], loss_history[-200:], agent)
            socketio.emit('dashboard_update', {'image': dashboard_img})
            
            # Clean up (optional, but good practice)
            del agent.Q 

        except Exception as e:
            print(f"Viz Error: {e}")

        socketio.emit('update_stats', {
            'episode': episode_count, 
            'score': round(float(score), 2)
        })

if __name__ == '__main__':
    print("❄️ FrozenLake Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
