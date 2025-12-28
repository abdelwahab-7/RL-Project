from flask_socketio import Namespace
import gymnasium as gym
import torch
import sys
import os

# Adjust paths if needed depending on where this file is relative to root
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

    def on_connect(self): print("✅ FrozenLake Connected")
    def on_disconnect(self): self.is_running = False

    def on_update_rewards(self, data):
        self.reward_params = data

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        # Setup Environment
        self.env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="rgb_array")
        self.env.S = self.env.observation_space.n
        self.env.A = self.env.action_space.n
        self.env.actions = list(range(self.env.A))
        
        # Setup Agent
        algo = data.get('algo', 'DQN')
        if algo == 'DQN': self.agent = DQN(state_dim=2, action_dim=self.env.A, lr=0.001)
        elif 'MC' in algo: self.agent = MC(self.env, epsilon=0.1)
        elif 'TD' in algo: self.agent = TD(self.env, epsilon=0.1)

        # Send Map
        desc = self.env.unwrapped.desc.astype(str).tolist()
        self.emit('map_layout', {'grid': desc})
        
        # Start Loop using the passed socketio instance
        self.socketio.start_background_task(self.run_loop, algo)

    def run_loop(self, algo):
        episode = 0
        rew_hist, loss_hist = [], []
        epsilon = 1.0

        while self.is_running:
            state_idx, _ = self.env.reset()
            score = 0
            ep_trace = []
            
            get_coords = lambda i: [(i%4)/3.0, (i//4)/3.0]

            while True:
                self.socketio.sleep(0.01)
                if not self.is_running: break

                if algo == 'DQN':
                    s_tensor = torch.tensor(get_coords(state_idx), dtype=torch.float)
                    action = self.agent.get_action(s_tensor, epsilon)
                else:
                    action = self.agent.choose_action(state_idx)
                
                next_idx, reward, term, trunc, _ = self.env.step(action)
                done = term or trunc
                
                # Reward Shaping
                r = self.reward_params['step_penalty']
                if reward == 1.0: r = self.reward_params['goal_reward']
                elif done and reward == 0.0: r = self.reward_params['hole_penalty']

                # Training Logic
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
            
            if algo == 'DQN' and epsilon > 0.05: epsilon *= 0.995
            episode += 1
            rew_hist.append(score)
            
            # Dashboard (Throttled)
            if episode % 2 == 0:
                try:
                    if algo != 'DQN': self.agent.Q = self.agent.q
                    img = generate_dashboard('frozenlake', rew_hist[-100:], loss_hist[-200:], self.agent)
                    self.emit('dashboard_update', {'image': img})
                    if algo != 'DQN': del self.agent.Q
                except: pass
            
            self.emit('update_stats', {'episode': episode, 'score': round(score, 2)})
