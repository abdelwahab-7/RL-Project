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
sys.path.append(os.path.dirname(__file__)) # For MC.py / TD.py

from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Global Variables
env = None
agent = None
is_running = False
current_algo = "DQN"

# --- DISCRETIZATION SETTINGS (For MC/TD) ---
# We chop the continuous world into a grid of 20x20 = 400 States
POS_BINS = np.linspace(-1.2, 0.6, 20)
VEL_BINS = np.linspace(-0.07, 0.07, 20)
NUM_STATES = 21 * 21 # Safety buffer for bin edges

# --- STATS ---
reward_history = []
loss_history = []
reward_params = {
    'height_weight': 1.0, 'speed_weight': 0.0, 'goal_reward': 100.0, 'time_penalty': -1.0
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
    reward_params['time_penalty'] = float(data.get('time_penalty', -1.0))
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start(data):
    global is_running, env, agent, reward_history, loss_history, current_algo
    if is_running: return

    is_running = True
    reward_history = []
    loss_history = []
    
    # 1. Get Algorithm Selection
    current_algo = data.get('algo', 'DQN')
    print(f"🚀 Starting MountainCar with Brain: {current_algo}")
    
    env = gym.make("MountainCar-v0")
    
    # --- PATCH ENV FOR TABULAR AGENTS ---
    # MC/TD expect env.S (States) and env.A (Actions)
    env.S = NUM_STATES
    env.A = env.action_space.n
    env.actions = list(range(env.A))

    # --- AGENT INITIALIZATION ---
    if current_algo == 'DQN':
        agent = DQN(state_dim=2, action_dim=env.A, lr=0.001)
    elif 'MC' in current_algo:
        agent = MC(env, epsilon=0.1, gamma=0.99)
    elif 'TD' in current_algo:
        # TD converges fast, alpha 0.2 is good for discretized physics
        agent = TD(env, epsilon=0.1, gamma=0.99, alpha=0.2) 

    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# --- HELPER: Turn Physics into an Index (0 - 440) ---
def get_discrete_state(state):
    pos, vel = state
    pos_bin = np.digitize(pos, POS_BINS)
    vel_bin = np.digitize(vel, VEL_BINS)
    # Convert 2D bin to 1D index
    return pos_bin + (vel_bin * 21)

def run_training_loop():
    global is_running, env, agent, reward_history, loss_history, current_algo
    print("--- 🏔️ MountainCar Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99
    
    current_episode_trace = [] 

    while is_running:
        state, info = env.reset()
        score = 0.0
        current_episode_trace = []
        
        # Initial State Prep
        if current_algo == 'DQN':
            state_input = torch.tensor(state, dtype=torch.float)
        else:
            state_input = get_discrete_state(state) # Convert float -> int
        
        while True:
            socketio.sleep(0.015) 
            
            # 1. Action
            if current_algo == 'DQN':
                action = agent.get_action(state_input, epsilon)
            else:
                action = agent.choose_action(state_input)
            
            # 2. Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 3. Custom Reward Shaping
            pos, vel = next_state
            height_norm = (pos + 1.2) / 1.8 
            
            r = reward_params['time_penalty'] 
            r += (height_norm * reward_params['height_weight'])
            r += (abs(vel) * reward_params['speed_weight'])
            
            if pos >= 0.5: 
                r += reward_params['goal_reward']
                done = True 
            
            # 4. Storage & Training
            if current_algo == 'DQN':
                next_input = torch.tensor(next_state, dtype=torch.float)
                agent.memory.insert((state, action, r, next_state, 1.0 if done else 0.0))
                loss = agent.train()
                if loss is not None: 
                    val = loss.item() if hasattr(loss, 'item') else loss
                    loss_history.append(val)
                    if len(loss_history) > 500: loss_history.pop(0)

                if total_steps % 500 == 0: agent.update_target_network()
                state_input = next_input

            else:
                # MC/TD: Store the Discrete Transition
                next_discrete = get_discrete_state(next_state)
                # Store (state_idx, action, reward)
                current_episode_trace.append((state_input, action, r))
                state_input = next_discrete

            # Send Frame
            socketio.emit('render_frame', {'pos': float(pos), 'vel': float(vel)})

            score += float(r)
            total_steps += 1
            
            if done:
                # Tabular Updates at End of Episode
                if current_algo == 'MC_FIRST': agent.first_visit_control(current_episode_trace)
                elif current_algo == 'MC_EVERY': agent.every_visit_control(current_episode_trace)
                elif current_algo == 'TD_SARSA': agent.TD0_control_SARSA(current_episode_trace)
                elif current_algo == 'TD_QLEARNING': agent.TD0_control_QLearning(current_episode_trace)
                break
        
        if current_algo == 'DQN' and epsilon > epsilon_min: epsilon *= epsilon_decay
            
        episode_count += 1
        reward_history.append(score)
        
        # --- VISUALIZE ---
        try:
            if current_algo == 'DQN':
                dashboard_img = generate_dashboard('mountaincar', reward_history[-100:], loss_history[-200:], agent)
            else:
                # Alias q to Q for the visualizer
                agent.Q = agent.q
                # Note: Passing 'None' for agent if visualizer doesn't support Tabular MountainCar yet
                # But if your visualizer is robust, it might handle the Q-Table.
                # Safe bet: pass agent, let visualizer handle it.
                dashboard_img = generate_dashboard('mountaincar', reward_history[-100:], [], agent)
                del agent.Q
            
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")

        socketio.emit('update_stats', {'episode': episode_count, 'score': round(score, 1)})

if __name__ == '__main__':
    print("🏔️ MountainCar Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
