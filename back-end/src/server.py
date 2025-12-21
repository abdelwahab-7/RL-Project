import eventlet
eventlet.monkey_patch()

from flask import Flask
from flask_socketio import SocketIO
import numpy as np

# --- IMPORTS ---
# Make sure your file is named exactly 'TD.py' in the src folder
from environments.GridWorld import GridWorld
from TD import TD 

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
    
    # 1. Instantiate Cartesian GridWorld (x, y)
    env = GridWorld(N=5, M=5)
    
    # 2. Instantiate TD Agent
    # We use a lower alpha (0.1) for stability
    agent = TD(env, epsilon=0.1, gamma=0.9, alpha=0.1)

    # 3. Send Map Layout to Frontend
    socketio.emit('map_data', {'grid': env.get_grid_layout()})
    
    # 4. Start Background Loop
    socketio.start_background_task(run_td_loop)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def run_td_loop():
    global is_running, env, agent
    print("--- 🧠 TD Control Loop Started ---")
    
    episode_count = 0
    
    while is_running:
        # --- Start Episode ---
        state_idx = env.reset()
        episode_data = [] 
        steps = 0
        
        while True:
            socketio.sleep(0.05) # Animation speed
            
            # A. Agent chooses action
            action = agent.choose_action(state_idx)
            
            # B. Environment Step
            next_state_idx, reward, done = env.step(action)
            
            # C. Store Data
            # Note: We store the reward received *after* taking the action
            episode_data.append((state_idx, action, reward))
            
            # D. Visualize Movement
            # divmod returns (row, col) which maps to (y, x) for the UI
            next_y, next_x = divmod(next_state_idx, env.M)
            socketio.emit('agent_move', {'x': next_x, 'y': next_y})
            
            state_idx = next_state_idx
            steps += 1
            
            if done or steps > 100:
                break
        
        # --- End Episode: TD Update ---
        # We process the whole episode at once (Offline TD)
        agent.TD0_control_QLearning(episode_data)
        
        episode_count += 1

        # --- Send Stats to UI ---
        send_stats(episode_count)

def send_stats(episode_count):
    value_grid = []
    policy_grid = []
    
    # Iterate Rows (y)
    for r in range(env.N):
        v_row = []
        p_row = []
        
        # Iterate Columns (x)
        for c in range(env.M):
            idx = r * env.M + c
            current_pos = (c, r) # Cartesian (x, y)
            
            # 1. Check if Trap
            if current_pos in env.traps:
                v_row.append(0)
                p_row.append("") 
            
            # 2. Check if Goal
            elif current_pos == env.goal_pos:
                v_row.append(100)
                p_row.append("G")
            
            # 3. Standard State
            else :
                q_vals = agent.q[idx]
                max_q = np.max(q_vals)
                best_a = np.argmax(q_vals)
                
                # If unvisited (all zeros) or very small, show nothing
                if np.all(q_vals == 0):
                    v_row.append(0)
                    p_row.append("") 
                else:
                    v_row.append(round(max_q, 2))
                    p_row.append(env.action_names[best_a]) 
        
        value_grid.append(v_row)
        policy_grid.append(p_row)

    socketio.emit('update_stats', {
        'values': value_grid, 
        'policy': policy_grid,
        'episode': episode_count
    })

if __name__ == '__main__':
    print("🔥 Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
