import eventlet
eventlet.monkey_patch()

from flask import Flask
from flask_socketio import SocketIO
import numpy as np
import random

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# --- CONFIGURATION (FIXED ARROWS) ---
GRID_SIZE = 5
GOAL = (4, 4)
ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)] # Left, Right, Up, Down
ACTION_NAMES = ['←', '→', '↑', '↓']          # Matches ACTIONS order
GAMMA = 0.9
EPSILON = 0.1 # Lower exploration for faster convergence

# --- THE MAP (0=Empty, 1=Wall, 2=Goal) ---
# Added a wall in the middle to force a path around
GRID_MAP = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0], # Wall here
    [0, 1, 0, 0, 0], # And here
    [0, 0, 0, 1, 2],
    [0, 0, 0, 0, 0]
]

is_running = False
q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
returns = {}

@socketio.on('connect')
def handle_connect():
    print("✅ Client connected")

@socketio.on('start_sim')
def handle_start():
    global is_running, q_table, returns
    if is_running: return
    
    # Reset
    is_running = True
    q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
    returns = {}
    
    # Send the new map to the frontend
    socketio.emit('map_data', {'grid': GRID_MAP})
    socketio.start_background_task(run_mc_control)

@socketio.on('stop_sim')
def handle_stop():
    global is_running
    is_running = False

def check_terminal(state):
    r, c = state
    # 1. Check Goal
    if (r, c) == GOAL:
        return 100, True
    # 2. Check Wall (Should not happen with correct movement logic, but good safety)
    if GRID_MAP[r][c] == 1:
        return -10, False # Penalty for hitting wall
    # 3. Living Cost
    return -1, False

def get_action(state, q_values):
    r, c = state
    if np.random.rand() < EPSILON:
        return np.random.choice([0, 1, 2, 3])
    else:
        return np.argmax(q_values[r, c])

def run_mc_control():
    global is_running, q_table, returns
    print("--- 🧠 MC Control Started with Obstacles ---")
    
    episode_count = 0
    
    while is_running:
        episode = []
        
        # Exploring Starts: Random valid start position
        while True:
            start_r = np.random.randint(0, GRID_SIZE)
            start_c = np.random.randint(0, GRID_SIZE)
            # Don't start on Goal or Wall
            if (start_r, start_c) != GOAL and GRID_MAP[start_r][start_c] != 1:
                break
            
        state = (start_r, start_c)
        
        # --- 1. GENERATE EPISODE ---
        steps = 0
        while True:
            socketio.sleep(0.05) # Very fast animation
            
            action_idx = get_action(state, q_table)
            
            # --- MOVEMENT LOGIC (With Wall Check) ---
            dr, dc = ACTIONS[action_idx]
            # Proposed new position
            test_r = max(0, min(GRID_SIZE-1, state[0] + dr))
            test_c = max(0, min(GRID_SIZE-1, state[1] + dc))
            
            # Check if proposed move is into a wall
            if GRID_MAP[test_r][test_c] == 1:
                # Hit a wall! Stay in the same state.
                new_r, new_c = state
            else:
                # Valid move
                new_r, new_c = test_r, test_c

            next_state = (new_r, new_c)
            reward, done = check_terminal(next_state)
            
            episode.append((state, action_idx, reward))
            
            # Visualize
            socketio.emit('agent_move', {'x': next_state[1], 'y': next_state[0]})
            
            state = next_state
            steps += 1
            if done or steps > 100: # Higher cap for longer paths
                break
        
        # --- 2. MC UPDATE (First Visit) ---
        G = 0
        visited_pairs = set()
        for i in range(len(episode)-1, -1, -1):
            s, a, r = episode[i]
            G = GAMMA * G + r
            if (s, a) not in visited_pairs:
                visited_pairs.add((s, a))
                if (s, a) not in returns:
                    returns[(s, a)] = []
                returns[(s, a)].append(G)
                q_table[s[0], s[1], a] = np.mean(returns[(s, a)])

        episode_count += 1

        # --- 3. SEND ANALYTICS ---
        value_grid = []
        policy_grid = []
        for r in range(GRID_SIZE):
            v_row = []
            p_row = []
            for c in range(GRID_SIZE):
                # Don't show stats for walls or unvisited states
                if GRID_MAP[r][c] == 1:
                    v_row.append(0)
                    p_row.append("")
                elif np.sum(q_table[r,c]) == 0 and (r,c) != GOAL:
                    v_row.append(0)
                    p_row.append("")
                else:
                    max_q = np.max(q_table[r, c])
                    v_row.append(round(max_q, 1))
                    best_a = np.argmax(q_table[r, c])
                    p_row.append(ACTION_NAMES[best_a] if (r,c) != GOAL else "GOAL")
            
            value_grid.append(v_row)
            policy_grid.append(p_row)

        socketio.emit('update_stats', {
            'values': value_grid, 
            'policy': policy_grid,
            'episode': episode_count
        })
        
        if episode_count % 10 == 0:
            print(f"Episode {episode_count} finished. Last Reward: {G:.1f}")

if __name__ == '__main__':
    print("🔥 Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
