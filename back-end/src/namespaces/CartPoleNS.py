from flask_socketio import Namespace
import gymnasium as gym
import numpy as np
import torch
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

class CartPoleNS(Namespace):
    def __init__(self, namespace, socketio):
        super().__init__(namespace)
        self.socketio = socketio
        self.is_running = False
        self.reward_params = {'angle': 1.0, 'pos': 1.0, 'fail': -10.0}
        self.hyperparams = {'alpha': 0.1, 'gamma': 0.99, 'epsilon': 1.0}
        
        # Bins for MC/TD
        self.P_B = np.linspace(-2.4, 2.4, 6)
        self.V_B = np.linspace(-3.0, 3.0, 6)
        self.A_B = np.linspace(-0.2, 0.2, 6)
        self.TV_B = np.linspace(-3.0, 3.0, 6)

    def on_connect(self): print("✅ CartPole Connected")
    def on_disconnect(self): self.is_running = False
    def on_stop_sim(self):
        print("🛑 Stopping CartPole...")
        self.is_running = False
    
    def on_update_rewards(self, data):
        self.reward_params = {
            'angle': float(data.get('angle', 1.0)), 
            'pos': float(data.get('pos', 1.0)), 
            'fail': float(data.get('fail', -10.0))
        }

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
        self.env = gym.make("CartPole-v1")
        self.env.S = 7**4 
        self.env.A = 2
        self.env.actions = [0, 1]

        algo = data.get('algo', 'DQN')
        if algo == 'DQN': self.agent = DQN(state_dim=4, action_dim=2, lr=0.0005)
        elif 'MC' in algo: self.agent = MC(self.env, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'])
        elif 'TD' in algo: self.agent = TD(self.env, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'], alpha=self.hyperparams['alpha'])
        
        self.socketio.start_background_task(self.run_loop, algo)

    def get_discrete(self, s):
        return np.digitize(s[0], self.P_B) + (np.digitize(s[1], self.V_B)*7) + \
               (np.digitize(s[2], self.A_B)*49) + (np.digitize(s[3], self.TV_B)*343)

    def run_loop(self, algo):
        episode = 0
        rew_hist, loss_hist = [], []
        params_hist = {'alpha': [], 'gamma': [], 'epsilon': []}
        alpha_sensitivity = []

        while self.is_running:
            if not self.is_running: break

            s, _ = self.env.reset()
            score = 0
            ep_trace = []
            s_in = torch.tensor(s, dtype=torch.float) if algo == 'DQN' else self.get_discrete(s)

            while True:
                self.socketio.sleep(0.02)
                if not self.is_running: break
                
                current_eps = self.hyperparams['epsilon']
                if algo == 'DQN': action = self.agent.get_action(s_in, current_eps)
                else: action = self.agent.choose_action(s_in)

                ns, _, term, trunc, _ = self.env.step(action)
                done = term or trunc
                self.emit('render_frame', {'x': float(ns[0]), 'theta': float(ns[2])})

                # --- INSTANT REWARD UPDATES ---
                # Reading self.reward_params directly inside the loop ensures UI updates apply immediately
                ang_s = (0.2 - abs(ns[2]))/0.2
                pos_s = (2.4 - abs(ns[0]))/2.4
                r = (ang_s * self.reward_params['angle']) + (pos_s * self.reward_params['pos'])
                if done: r = self.reward_params['fail']

                if algo == 'DQN':
                    ns_in = torch.tensor(ns, dtype=torch.float)
                    self.agent.memory.insert((s, action, r, ns, 1.0 if done else 0.0))
                    loss = self.agent.train()
                    if loss: loss_hist.append(loss if not hasattr(loss,'item') else loss.item())
                    if episode % 5 == 0: self.agent.update_target_network()
                    s_in = ns_in; s = ns
                else:
                    ns_in = self.get_discrete(ns)
                    ep_trace.append((s_in, action, r))
                    s_in = ns_in
                
                score += 1
                if done:
                    if algo != 'DQN': 
                        if algo == 'TD_QLEARNING': self.agent.TD0_control_QLearning(ep_trace)
                        elif algo == 'TD_SARSA': self.agent.TD0_control_SARSA(ep_trace)
                        elif algo == 'MC_FIRST': self.agent.first_visit_control(ep_trace)
                        elif algo == 'MC_EVERY': self.agent.every_visit_control(ep_trace)
                    break
            
            if algo == 'DQN' and self.hyperparams['epsilon'] > 0.05: 
                self.hyperparams['epsilon'] *= 0.99
                
            episode += 1
            rew_hist.append(score)
            
            params_hist['alpha'].append(self.hyperparams['alpha'])
            params_hist['gamma'].append(self.hyperparams['gamma'])
            params_hist['epsilon'].append(self.hyperparams['epsilon'])
            avg_score = np.mean(rew_hist[-10:]) if len(rew_hist) > 0 else score
            alpha_sensitivity.append((self.hyperparams['alpha'], avg_score))
            
            # Dashboard Updates Every Episode
            try:
                if algo != 'DQN': self.agent.Q = self.agent.q
                img = generate_dashboard(
                    'cartpole', 
                    rew_hist[-100:], 
                    loss_hist[-200:], 
                    self.agent, 
                    {k:v[-100:] for k,v in params_hist.items()},
                    alpha_sensitivity[-50:]
                )
                self.emit('dashboard_update', {'image': img})
                if algo != 'DQN': del self.agent.Q
            except Exception as e: print(f"Viz Error: {e}")
            
            self.emit('update_stats', {'episode': episode, 'score': score})
