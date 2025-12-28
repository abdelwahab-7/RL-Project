import eventlet
eventlet.monkey_patch()

import sys
import os
import gymnasium as gym
import numpy as np
import torch
import math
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
# CartPole has 4 dimensions. We use 6 bins for each => 6^4 = 1296 states.
# This is small enough for the browser to learn quickly.
POS_BINS = np.linspace(-2.4, 2.4, 6)
VEL_BINS = np.linspace(-3.0, 3.0, 6)
ANG_BINS = np.linspace(-0.2, 0.2, 6)
TIP_BINS = np.linspace(-3.0, 3.0, 6)
NUM_STATES = 7 * 7 * 7 * 7 # (Bins + 1)^4

# --- STATS ---
reward_history = []
loss_history = []
reward_params = {
    'angle_weight': 1.0,   
    'pos_weight': 1.0,     
    'fail_penalty': -10.0  
}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected to CartPole Server")

@socketio.on('update_rewards')
def handle_reward_update(data):
    global reward_params
    reward_params['angle_weight'] = float(data.get('angle', 1.0))
    reward_params['pos_weight'] = float(data.get('pos', 1.0))
    reward_params['fail_penalty'] = float(data.get('fail', -10.0))
    print(f"🎛️ Rewards Updated: {reward_params}")

@socketio.on('start_sim')
def handle_start(data):
    global is_running, env, agent, reward_history, loss_history, current_algo
    if is_running: return

    is_running = True
    reward_history = [] 
    loss_history = []
    
    current_algo = data.get('algo', 'DQN')
    print(f"🚀 Starting CartPole with Brain: {current_algo}")
    
    env = gym.make("CartPole-v1")
    
    # --- PATCH ENV FOR TABULAR AGENTS ---
    env.S = NUM_STATES
    env.A = env.action_space.n
    env.actions = list(range(env.A))

    # --- AGENT INITIALIZATION ---
    if current_algo == 'DQN':
        agent = DQN(state_dim=4, action_dim=env.A, lr=0.0005)
    elif 'MC' in current_algo:
        agent = MC(env, epsilon=0.1, gamma=0.99)
    elif 'TD' in current_algo:
        agent = TD(env, epsilon=0.1, gamma=0.99, alpha=0.1)
    
    socketio.start_background_task(run_training_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

# --- HELPER: Turn 4D Physics into 1D Index ---
def get_discrete_state(state):
    x, x_dot, theta, theta_dot = state
    
    b_x = np.digitize(x, POS_BINS)
    b_v = np.digitize(x_dot, VEL_BINS)
    b_t = np.digitize(theta, ANG_BINS)
    b_tv = np.digitize(theta_dot, TIP_BINS)
    
    # Flatten 4D index to 1D
    # Index = x + (v * 7) + (t * 49) + (tv * 343)
    return b_x + (b_v * 7) + (b_t * 49) + (b_tv * 343)

def run_training_loop():
    global is_running, env, agent, reward_params, reward_history, loss_history, current_algo
    print("--- ⚖️ CartPole Training Started ---")
    
    episode_count = 0
    total_steps = 0
    epsilon = 1.0
    
    current_episode_trace = []

    while is_running:
        state, info = env.reset()
        score = 0
        current_episode_trace = []
        
        # Initial State Prep
        if current_algo == 'DQN':
            state_input = torch.tensor(state, dtype=torch.float)
        else:
            state_input = get_discrete_state(state) # Convert to int
        
        while True:
            socketio.sleep(0.02)
            
            # 1. Action
            if current_algo == 'DQN':
                action = agent.get_action(state_input, epsilon)
            else:
                action = agent.choose_action(state_input)
            
            # 2. Step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 3. Send Data
            socketio.emit('render_frame', {'x': float(next_state[0]), 'theta': float(next_state[2])})
            
            # 4. Custom Reward Calculation
            x, x_dot, theta, theta_dot = next_state
            
            angle_limit = env.unwrapped.theta_threshold_radians
            angle_score = (angle_limit - abs(theta)) / angle_limit
            
            pos_limit = env.unwrapped.x_threshold
            pos_score = (pos_limit - abs(x)) / pos_limit
            
            r = (angle_score * reward_params['angle_weight']) + \
                (pos_score * reward_params['pos_weight'])
            
            if done: 
                r = reward_params['fail_penalty']
            
            # 5. Storage & Training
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
                state = next_state # Keep raw state for DQN memory

            else:
                # MC/TD Storage
                next_discrete = get_discrete_state(next_state)
                current_episode_trace.append((state_input, action, r))
                state_input = next_discrete

            score += 1
            total_steps += 1
            
            if done:
                # Tabular Updates
                if current_algo == 'MC_FIRST': agent.first_visit_control(current_episode_trace)
                elif current_algo == 'MC_EVERY': agent.every_visit_control(current_episode_trace)
                elif current_algo == 'TD_SARSA': agent.TD0_control_SARSA(current_episode_trace)
                elif current_algo == 'TD_QLEARNING': agent.TD0_control_QLearning(current_episode_trace)
                break
        
        # Decay Epsilon (DQN only)
        if current_algo == 'DQN' and epsilon > 0.05: epsilon *= 0.99
            
        episode_count += 1
        reward_history.append(score)
        
        # --- GENERATE DASHBOARD ---
        try:
            if current_algo == 'DQN':
                dashboard_img = generate_dashboard('cartpole', reward_history[-100:], loss_history[-200:], agent)
            else:
                # Alias q for visualization (Note: Phase Portrait might be empty for tabular, 
                # but Score History will work perfectly)
                agent.Q = agent.q
                dashboard_img = generate_dashboard('cartpole', reward_history[-100:], [], None)
                del agent.Q
                
            socketio.emit('dashboard_update', {'image': dashboard_img})
        except Exception as e:
            print(f"Viz Error: {e}")
            
        socketio.emit('update_stats', {'episode': episode_count, 'score': score})

if __name__ == '__main__':
    print("🔥 CartPole Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
