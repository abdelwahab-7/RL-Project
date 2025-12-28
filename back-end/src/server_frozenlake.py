import eventlet
eventlet.monkey_patch()

import sys
import os
import gymnasium as gym
import numpy as np
import torch
from flask import Flask
from flask_socketio import SocketIO

# --- IMPORTS ---
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils')) 
# Assuming MC.py and TD.py are in src/
sys.path.append(os.path.dirname(__file__)) 

from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global variables
env = None
agent = None
is_running = False
current_algo = "DQN"

# --- STATS ---
reward_history = []
loss_history = []
reward_params = { 'step_penalty': -0.01, 'hole_penalty': -5.0, 'goal_reward': 20.0 }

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
def handle_start(data):
    global is_running, env, agent, reward_history, loss_history, current_algo
    if is_running: return

    is_running = True
    reward_history = []
    loss_history = []
    
    current_algo = data.get('algo', 'DQN')
    print(f"🚀 Starting Simulation with Brain: {current_algo}")

    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
    
    # --- WRAPPER FOR MC/TD EXPECTATIONS ---
    # Your MC/TD classes expect env.S, env.A, and env.actions
    # Gymnasium uses env.observation_space.n, etc.
    # We patch the env object to satisfy your classes without changing them.
    env.S = env.observation_space.n
    env.A = env.action_space.n
    env.actions = list(range(env.A))

    # --- AGENT INITIALIZATION ---
    if current_algo == 'DQN':
        # DQN needs coordinate dims (2), actions (4)
        agent = DQN(state_dim=2, action_dim=env.A, lr=0.001)
    elif 'MC' in current_algo:
        agent = MC(env, epsilon=0.1, gamma=0.99)
    elif 'TD' in current_algo:
        agent = TD(env, epsilon=0.1, gamma=0.99, alpha=0.1)

    # Send Layout
    desc = env.unwrapped.desc.astype(str).tolist() 
    socketio.emit('map_layout', {'grid': desc})

    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def get_coordinate_state(state_idx):
    row = state_idx // 4
    col = state_idx % 4
    return [col / 3.0, row / 3.0]

def run_training_loop():
    global is_running, env, agent, reward_history, loss_history, current_algo
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0 # For DQN
    
    # We maintain a separate episode list for MC/TD because your classes
    # expect the full episode for updates.
    current_episode_trace = [] 

    while is_running:
        state_idx, info = env.reset()
        score = 0.0
        current_episode_trace = []
        
        # Prepare initial state for DQN (Tensor)
        state_tensor = torch.tensor(get_coordinate_state(state_idx), dtype=torch.float)
        
        while True:
            socketio.sleep(0.01) # Speed control
            
            # --- 1. CHOOSE ACTION ---
            if current_algo == 'DQN':
                action = agent.get_action(state_tensor, epsilon)
            else:
                # MC and TD use `choose_action` and internal epsilon
                action = agent.choose_action(state_idx)
            
            # --- 2. STEP ---
            next_state_idx, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # --- 3. REWARD SHAPING ---
            r = reward_params['step_penalty']
            if reward == 1.0: r = reward_params['goal_reward']
            elif done and reward == 0.0: r = reward_params['hole_penalty']

            # --- 4. STORAGE / UPDATES ---
            
            if current_algo == 'DQN':
                # Online Learning
                next_tensor = torch.tensor(get_coordinate_state(next_state_idx), dtype=torch.float)
                agent.memory.insert((get_coordinate_state(state_idx), action, r, get_coordinate_state(next_state_idx), 1.0 if done else 0.0))
                
                loss = agent.train()
                if loss is not None: loss_history.append(loss)
                if total_steps % 100 == 0: agent.update_target_network()
                state_tensor = next_tensor

            else:
                # MC / TD (Your Code Style: Episode Collection)
                # Store (state, action, reward)
                # Note: Your TD code expects (s, a, r) tuples in the list
                current_episode_trace.append((state_idx, action, r))

            # Visualization move
            socketio.emit('agent_move', {'row': int(state_idx // 4), 'col': int(state_idx % 4)})
            
            score += r
            state_idx = next_state_idx
            total_steps += 1
            
            if done:
                # --- END OF EPISODE UPDATES ---
                
                # 1. Handle Terminal State for MC/TD trace
                # Your code reads `episode[t+1]`. To prevent IndexErrors and handle the terminal step logic
                # in your `TD0_predict` or `TD0_control`, we usually append the final state.
                # Looking at your TD code: `term_state, term_action, term_reward = episode[-1]`
                # It expects the last entry to be the terminal one.
                # So we are good with the trace we built.
                
                # 2. Call the Specific Algorithm Method
                if current_algo == 'MC_FIRST':
                    agent.first_visit_control(current_episode_trace)
                elif current_algo == 'MC_EVERY':
                    agent.every_visit_control(current_episode_trace)
                elif current_algo == 'TD_SARSA':
                    # Your TD code needs (next_state, next_action) for the loop.
                    # We need to make sure the trace logic matches exactly what your loop expects.
                    agent.TD0_control_SARSA(current_episode_trace)
                elif current_algo == 'TD_QLEARNING':
                    agent.TD0_control_QLearning(current_episode_trace)

                # Send final resting place
                socketio.emit('agent_move', {'row': int(state_idx // 4), 'col': int(state_idx % 4)})
                break
        
        # Decay Epsilon for DQN only (Your MC/TD classes handle epsilon internally or fixed)
        if current_algo == 'DQN' and epsilon > 0.05: 
            epsilon *= 0.995
            
        episode_count += 1
        reward_history.append(score)
        
        # --- DASHBOARD GENERATION ---
        try:
            # Prepare Q-Table for Visualizer
            if current_algo == 'DQN':
                fake_q = {}
                with torch.no_grad():
                    for i in range(16):
                        c = get_coordinate_state(i)
                        t = torch.tensor(c, dtype=torch.float).to(agent.device)
                        fake_q[i] = agent.policy_QN(t.unsqueeze(0)).cpu().numpy()[0]
                agent.Q = fake_q 
                dash_img = generate_dashboard('frozenlake', reward_history[-100:], loss_history[-200:], agent)
                del agent.Q
            else:
                # YOUR MC/TD classes use 'self.q' (lowercase)
                # Visualizer expects 'agent.Q' (uppercase)
                # We alias it temporarily
                agent.Q = agent.q
                dash_img = generate_dashboard('frozenlake', reward_history[-100:], [], agent)
                del agent.Q # Clean up alias
            
            socketio.emit('dashboard_update', {'image': dash_img})
        except Exception as e:
            print(f"Viz Error: {e}")

        socketio.emit('update_stats', {'episode': episode_count, 'score': round(float(score), 2)})

if __name__ == '__main__':
    print("❄️ FrozenLake Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
