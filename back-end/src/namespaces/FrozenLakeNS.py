from flask_socketio import Namespace
import gymnasium as gym
import torch
import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# Fix Font Warnings (Optional)
plt.rcParams['font.family'] = 'DejaVu Sans' 

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

class FrozenLakeNS(Namespace):
    def __init__(self, namespace, socketio):
        super().__init__(namespace)
        self.socketio = socketio
        self.is_running = False
        self.reward_params = {'step_penalty': -0.01, 'hole_penalty': -5.0, 'goal_reward': 20.0}
        self.hyperparams = {'alpha': 0.1, 'gamma': 0.99, 'epsilon': 1.0}

    def on_connect(self): print("✅ FrozenLake Connected")
    def on_disconnect(self): self.is_running = False
    def on_stop_sim(self): self.is_running = False
    def on_update_rewards(self, data): self.reward_params = data

    def on_update_params(self, data):
        self.hyperparams['alpha'] = float(data.get('alpha', 0.1))
        self.hyperparams['gamma'] = float(data.get('gamma', 0.99))
        self.hyperparams['epsilon'] = float(data.get('epsilon', 1.0))
        
        if hasattr(self, 'agent') and self.agent:
            if hasattr(self.agent, 'alpha'): self.agent.alpha = self.hyperparams['alpha']
            if hasattr(self.agent, 'gamma'): self.agent.gamma = self.hyperparams['gamma']
            if hasattr(self.agent, 'epsilon'): self.agent.epsilon = self.hyperparams['epsilon']

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        # 1. Setup Environment
        self.env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
        
        # 2. PATCH THE UNWRAPPED ENV (Fixes the AttributeError)
        self.env.unwrapped.S = self.env.observation_space.n
        self.env.unwrapped.A = self.env.action_space.n
        self.env.unwrapped.actions = list(range(self.env.action_space.n))
        
        algo = data.get('algo', 'DQN')
        
        # 3. Pass UNWRAPPED env to Tabular Agents so they can see .actions
        if algo == 'DQN': 
            self.agent = DQN(state_dim=2, action_dim=self.env.action_space.n, lr=0.001)
        elif 'MC' in algo: 
            self.agent = MC(self.env.unwrapped, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'])
        elif 'TD' in algo: 
            self.agent = TD(self.env.unwrapped, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'], alpha=self.hyperparams['alpha'])

        # Send Map
        try:
            desc = self.env.unwrapped.desc.astype(str).tolist()
            self.emit('map_layout', {'grid': desc})
        except: pass
        
        self.socketio.start_background_task(self.run_loop, algo)

    def run_loop(self, algo):
        episode = 0
        rew_hist, loss_hist = [], []
        params_hist = {'alpha': [], 'gamma': [], 'epsilon': []}
        alpha_sensitivity = [] 
        
        while self.is_running:
            if not self.is_running: break
            state_idx, _ = self.env.reset()
            score = 0
            ep_trace = []
            get_coords = lambda i: [(i%4)/3.0, (i//4)/3.0]

            while True:
                self.socketio.sleep(0.01)
                if not self.is_running: break

                if algo == 'DQN':
                    s_tensor = torch.tensor(get_coords(state_idx), dtype=torch.float)
                    action = self.agent.get_action(s_tensor, self.hyperparams['epsilon'])
                else:
                    action = self.agent.choose_action(state_idx)
                
                next_idx, reward, term, trunc, _ = self.env.step(action)
                done = term or trunc
                
                r = self.reward_params['step_penalty']
                if reward == 1.0: r = self.reward_params['goal_reward']
                elif done and reward == 0.0: r = self.reward_params['hole_penalty']

                if algo == 'DQN':
                    self.agent.memory.insert((get_coords(state_idx), action, r, get_coords(next_idx), 1.0 if done else 0.0))
                    loss = self.agent.train()
                    if loss: loss_hist.append(loss if not hasattr(loss,'item') else loss.item())
                    if episode % 5 == 0: self.agent.update_target_network()
                else:
                    ep_trace.append((state_idx, action, r))

                self.emit('agent_move', {'row': state_idx//4, 'col': state_idx%4})
                state_idx = next_idx
                score += r
                
                if done:
                    if algo != 'DQN': 
                        if algo == 'MC_FIRST': self.agent.first_visit_control(ep_trace)
                        elif algo == 'MC_EVERY': self.agent.every_visit_control(ep_trace)
                        elif algo == 'TD_SARSA': self.agent.TD0_control_SARSA(ep_trace)
                        elif algo == 'TD_QLEARNING': self.agent.TD0_control_QLearning(ep_trace)
                    break
            
            if algo == 'DQN' and self.hyperparams['epsilon'] > 0.05: 
                self.hyperparams['epsilon'] *= 0.995

            episode += 1
            rew_hist.append(score)
            
            # Record Params
            params_hist['alpha'].append(self.hyperparams['alpha'])
            params_hist['gamma'].append(self.hyperparams['gamma'])
            params_hist['epsilon'].append(self.hyperparams['epsilon'])

            # Alpha Sensitivity
            if episode % 10 == 0:
                avg_score = np.mean(rew_hist[-10:])
                alpha_sensitivity.append((self.hyperparams['alpha'], avg_score))

            if episode % 2 == 0:
                try:
                    if algo != 'DQN': self.agent.Q = self.agent.q
                    img = generate_dashboard(
                        'frozenlake', 
                        rew_hist[-100:], 
                        loss_hist[-200:], 
                        self.agent, 
                        {k:v[-100:] for k,v in params_hist.items()},
                        alpha_sensitivity[-50:]
                    )
                    self.emit('dashboard_update', {'image': img})
                    if algo != 'DQN': del self.agent.Q
                except Exception as e: print(f"Viz Error: {e}")
            
            self.emit('update_stats', {'episode': episode, 'score': round(score, 2)})
