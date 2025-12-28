from flask_socketio import Namespace
import gymnasium as gym
import numpy as np
import torch
import sys, os

# Allow imports from parent directories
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
        
        # Bins for MC/TD
        self.P_B = np.linspace(-2.4, 2.4, 6)
        self.V_B = np.linspace(-3.0, 3.0, 6)
        self.A_B = np.linspace(-0.2, 0.2, 6)
        self.TV_B = np.linspace(-3.0, 3.0, 6)

    def on_connect(self): 
        print("✅ CartPole Connected")

    def on_disconnect(self): 
        self.is_running = False
    
    def on_update_rewards(self, data):
        self.reward_params = {
            'angle': float(data.get('angle', 1.0)), 
            'pos': float(data.get('pos', 1.0)), 
            'fail': float(data.get('fail', -10.0))
        }

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        self.env = gym.make("CartPole-v1")
        # Patch env for tabular agents
        self.env.S = 7**4 
        self.env.A = 2
        self.env.actions = [0, 1]

        algo = data.get('algo', 'DQN')
        if algo == 'DQN': self.agent = DQN(state_dim=4, action_dim=2, lr=0.0005)
        elif 'MC' in algo: self.agent = MC(self.env, epsilon=0.1)
        elif 'TD' in algo: self.agent = TD(self.env, epsilon=0.1)
        
        self.socketio.start_background_task(self.run_loop, algo)

    def get_discrete(self, s):
        # Convert continuous state to discrete index
        return np.digitize(s[0], self.P_B) + (np.digitize(s[1], self.V_B)*7) + \
               (np.digitize(s[2], self.A_B)*49) + (np.digitize(s[3], self.TV_B)*343)

    def run_loop(self, algo):
        episode, epsilon = 0, 1.0
        rew_hist, loss_hist = [], []

        while self.is_running:
            s, _ = self.env.reset()
            score = 0
            ep_trace = []
            
            s_in = torch.tensor(s, dtype=torch.float) if algo == 'DQN' else self.get_discrete(s)

            while True:
                self.socketio.sleep(0.02)
                if not self.is_running: break
                
                if algo == 'DQN': action = self.agent.get_action(s_in, epsilon)
                else: action = self.agent.choose_action(s_in)

                ns, _, term, trunc, _ = self.env.step(action)
                done = term or trunc

                self.emit('render_frame', {'x': float(ns[0]), 'theta': float(ns[2])})

                # Reward Calculation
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
            
            if algo == 'DQN' and epsilon > 0.05: epsilon *= 0.99
            episode += 1
            rew_hist.append(score)
            
            # Dashboard (Throttled)
            if episode % 2 == 0:
                try:
                    img = generate_dashboard('cartpole', rew_hist[-100:], loss_hist[-200:], None)
                    self.emit('dashboard_update', {'image': img})
                except: pass
            
            self.emit('update_stats', {'episode': episode, 'score': score})
