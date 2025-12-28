import os
import sys
import gymnasium as gym

# Force Python to see the 'src' folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import Agents
from agents.MC import MC
from agents.TD import TD
from agents.DQN.DQN_master import DQN

# Optional: Import GridWorld if it exists, otherwise skip
try:
    from environments.GridWorld import GridWorld
except ImportError:
    GridWorld = None

def get_environment(env_name):
    """Returns the Environment Object and its dimensions"""
    
    if env_name == 'gridworld':
        if GridWorld is None:
            raise ValueError("GridWorld module not found.")
        env = GridWorld(N=5, M=5)
        state_dim = 2 # x, y
        action_dim = 4
        return env, state_dim, action_dim
        
    elif env_name == 'frozenlake':
        # 4x4 Map = 16 States
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
        
        # --- INJECT ATTRIBUTES FOR MC/TD AGENTS ---
        env.S = 16
        env.A = 4
        env.actions = [0, 1, 2, 3]
        # ------------------------------------------
        
        state_dim = 16 
        action_dim = 4
        return env, state_dim, action_dim

    elif env_name == 'cartpole':
        env = gym.make("CartPole-v1")
        
        # Patch for Tabular Agents (Note: CartPole is continuous, so S=4 is small for tabular)
        env.S = 4
        env.A = 2
        env.actions = [0, 1]
        
        state_dim = 4
        action_dim = 2
        return env, state_dim, action_dim
        
    elif env_name == 'mountaincar':
        env = gym.make("MountainCar-v0")
        
        env.S = 2
        env.A = 3
        env.actions = [0, 1, 2]
        
        state_dim = 2
        action_dim = 3
        return env, state_dim, action_dim
    
    # Fallback for Breakout or others
    elif env_name == 'breakout':
         # If you have a specific breakout setup, add it here
         # For now we raise error or return dummy
         raise ValueError("Breakout environment not yet configured in factory.")
        
    raise ValueError(f"Unknown Environment: {env_name}")

def get_agent(algo_name, env, state_dim, action_dim, config):
    """Returns the Agent Object configured with hyperparams"""
    
    # --- CRITICAL FIX: Handle 'alpha' (TD) vs 'learningRate' (DQN) ---
    lr_val = config.get('learningRate')
    alpha_val = config.get('alpha')
    
    # Use whichever one was sent, defaulting to 0.001
    final_lr = float(lr_val) if lr_val else (float(alpha_val) if alpha_val else 0.001)
    # -----------------------------------------------------------------

    gamma = float(config.get('gamma', 0.99))
    epsilon = float(config.get('epsilon', 1.0))
    
    if algo_name == 'DQN':
        return DQN(state_dim, action_dim, lr=final_lr, gamma=gamma)
    
    elif algo_name == 'MC':
        return MC(env, epsilon=epsilon, gamma=gamma)
        
    elif algo_name == 'SARSA':
        # Pass final_lr as 'alpha'
        return TD(env, epsilon=epsilon, gamma=gamma, alpha=final_lr)
        
    elif algo_name == 'QLearning':
        # Pass final_lr as 'alpha'
        return TD(env, epsilon=epsilon, gamma=gamma, alpha=final_lr)
        
    raise ValueError(f"Unknown Algorithm: {algo_name}")
