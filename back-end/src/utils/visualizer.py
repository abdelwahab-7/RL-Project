import matplotlib
matplotlib.use('Agg') # Backend for server (no GUI window)
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import torch
import seaborn as sns

# Set Dark Theme
plt.style.use('dark_background')

def generate_dashboard(env_name, reward_history, loss_history, agent=None):
    """
    Universal Dashboard Generator.
    - env_name: 'breakout', 'cartpole', 'mountaincar', 'frozenlake'
    - agent: Can be DQN (Neural Net) or MC/TD (Tabular dictionary/array)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor('#222222') 
    
    # --- PANEL 1: SCORE HISTORY (Universal) ---
    if len(reward_history) > 0:
        ax1.plot(reward_history, color='#3498db', linewidth=2)
        ax1.set_title("Score History", color='white', weight='bold')
        ax1.set_xlabel("Episode", color='#aaaaaa')
        ax1.grid(color='#444444', linestyle='--', alpha=0.5)
        # Trend line
        if len(reward_history) > 10:
            window = 10
            avg = [sum(reward_history[max(0, i-window):i+1])/(i-max(0, i-window)+1) for i in range(len(reward_history))]
            ax1.plot(avg, color='white', linestyle='--', alpha=0.6, linewidth=1)
    else:
        ax1.text(0.5, 0.5, "Waiting for Scores...", ha='center', color='#666')
    
    # --- PANEL 2: LOSS HISTORY (Algo Specific) ---
    # Only DQN produces "Loss". MC/TD do not.
    if len(loss_history) > 0:
        ax2.plot(loss_history, color='#e74c3c', linewidth=1)
        ax2.set_title("Training Loss (DQN)", color='white', weight='bold')
        ax2.set_xlabel("Step", color='#aaaaaa')
        ax2.set_yscale('log')
        ax2.grid(color='#444444', linestyle='--', alpha=0.5)
    else:
        # If using MC/TD, this graph will just say "Not Applicable"
        msg = "Not Applicable for Tabular" if agent and hasattr(agent, 'Q') else "Buffering Data..."
        ax2.text(0.5, 0.5, msg, ha='center', color='#666')

    # --- PANEL 3: INTELLIGENT HEATMAP (Env Specific) ---
    if agent:
        try:
            # A. BREAKOUT (Spatial Map)
            if env_name == 'breakout' and hasattr(agent, 'policy_QN'):
                draw_breakout_heatmap(ax3, agent)

            # B. CARTPOLE (Phase Portrait: Angle vs Velocity)
            elif env_name == 'cartpole' and hasattr(agent, 'policy_QN'):
                draw_cartpole_phase(ax3, agent)

            # C. MOUNTAIN CAR (Position vs Velocity)
            elif env_name == 'mountaincar' and hasattr(agent, 'policy_QN'):
                draw_mountaincar_heatmap(ax3, agent)
            
            # D. FROZEN LAKE (Tabular Grid)
            elif env_name == 'frozenlake':
                draw_frozenlake_grid(ax3, agent)

            else:
                ax3.text(0.5, 0.5, "Viz Not Implemented\nFor This Combo", ha='center', color='#666')

        except Exception as e:
            ax3.text(0.5, 0.5, f"Heatmap Error:\n{str(e)}", ha='center', color='red', fontsize=8)
    else:
        ax3.text(0.5, 0.5, "Agent Not Loaded", ha='center', color='#666')

    # --- SAVE ---
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return image_base64

# --- HELPER DRAWING FUNCTIONS ---

def draw_breakout_heatmap(ax, agent):
    grid_size = 20
    q_map = np.zeros((grid_size, grid_size))
    # Fix Paddle in Center
    fixed_paddle = 0.5
    with torch.no_grad():
        for r in range(grid_size):
            for c in range(grid_size):
                state = torch.tensor([c/grid_size, r/grid_size, 0.02, 0.03, fixed_paddle], dtype=torch.float).to(agent.device)
                q_map[r, c] = agent.policy_QN(state.unsqueeze(0)).max().item()
    sns.heatmap(q_map, ax=ax, cmap='viridis', cbar=False, xticklabels=False, yticklabels=False)
    ax.set_title("Value Map (Paddle Centered)", color='white')
    ax.set_ylabel("Ball Y")
    ax.set_xlabel("Ball X")

def draw_cartpole_phase(ax, agent):
    # X-axis: Angle (-0.2 to 0.2 rad), Y-axis: Angular Vel (-2.0 to 2.0)
    grid_size = 30
    q_map = np.zeros((grid_size, grid_size))
    angles = np.linspace(-0.25, 0.25, grid_size)
    vels = np.linspace(-2.0, 2.0, grid_size)
    
    with torch.no_grad():
        for i, vel in enumerate(vels):
            for j, ang in enumerate(angles):
                # State: [Pos=0, Vel=0, Angle, AngVel]
                state = torch.tensor([0.0, 0.0, ang, vel], dtype=torch.float).to(agent.device)
                q_map[i, j] = agent.policy_QN(state.unsqueeze(0)).max().item()
                
    sns.heatmap(q_map, ax=ax, cmap='magma', cbar=False, xticklabels=False, yticklabels=False)
    ax.set_title("Phase Portrait (Angle vs AngVel)", color='white')
    ax.set_xlabel("Pole Angle (Left <-> Right)")
    ax.set_ylabel("Angular Velocity")

def draw_mountaincar_heatmap(ax, agent):
    # X-axis: Position (-1.2 to 0.6), Y-axis: Velocity (-0.07 to 0.07)
    grid_size = 30
    q_map = np.zeros((grid_size, grid_size))
    pos = np.linspace(-1.2, 0.6, grid_size)
    vels = np.linspace(-0.07, 0.07, grid_size)
    
    with torch.no_grad():
        for i, v in enumerate(vels):
            for j, p in enumerate(pos):
                state = torch.tensor([p, v], dtype=torch.float).to(agent.device)
                q_map[i, j] = agent.policy_QN(state.unsqueeze(0)).max().item()

    # Flip Y-axis so positive velocity is UP
    sns.heatmap(np.flipud(q_map), ax=ax, cmap='inferno', cbar=False, xticklabels=False, yticklabels=False)
    ax.set_title("Mountain Landscape (Pos vs Vel)", color='white')
    ax.set_xlabel("Car Position")
    ax.set_ylabel("Velocity")

def draw_frozenlake_grid(ax, agent):
    # Only for Tabular Agents
    if hasattr(agent, 'Q'):
        # Assuming Q is (16, 4) or Dict
        # We need to extract max Q for each state 0-15
        map_vals = np.zeros((4, 4))
        for r in range(4):
            for c in range(4):
                s = r * 4 + c
                if isinstance(agent.Q, dict):
                    # Handle DefaultDict
                    vals = agent.Q[s] if s in agent.Q else [0]*4
                    map_vals[r, c] = max(vals)
                else:
                    # Numpy Array
                    map_vals[r, c] = np.max(agent.Q[s])
        
        sns.heatmap(map_vals, ax=ax, cmap='Blues', annot=True, cbar=False, fmt=".1f")
        ax.set_title("Ice Lake Value Map", color='white')
        ax.axis('off')
