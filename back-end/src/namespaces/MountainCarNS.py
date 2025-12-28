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

class MountainCarNS(Namespace):
    def __init__(self, namespace, socketio):
        super().__init__(namespace)
        self.socketio = socketio
        self.is_running = False
        self.reward_params = {'height': 1.0, 'speed': 0.0, 'goal': 100.0, 'time': -1.0}
        self.POS_BINS = np.linspace(-1.2, 0.6, 20)
        self.VEL_BINS = np.linspace(-0.07, 0.07, 20)

    def on_connect(self): print("✅ MountainCar Connected")
    def on_disconnect(self): self.is_running = False
    
    def on_update_rewards(self, data):
        self.reward_params = {
            'height': float(data.get('height', 0)), 'speed': float(data.get('speed', 0)),
            'goal': float(data.get('goal', 100)), 'time': float(data.get('time_penalty', -1.0))
        }

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        self.env = gym.make("MountainCar-v0")
        self.env.S = 21 * 21
        self.env.A = self.env.action_space.n
        self.env.actions = list(range(self.env.A))
        
        algo = data.get('algo', 'DQN')
        if algo == 'DQN': self.agent = DQN(state_dim=2, action_dim=self.env.A, lr=0.001)
        elif 'MC' in algo: self.agent = MC(self.env, epsilon=0.1)
        elif 'TD' in algo: self.agent = TD(self.env, epsilon=0.1, alpha=0.2)

        self.socketio.start_background_task(self.run_loop, algo)

    def get_discrete(self, s):
        p, v = s
        return np.digitize(p, self.POS_BINS) + (np.digitize(v, self.VEL_BINS) * 21)

    def run_loop(self, algo):
        episode, epsilon = 0, 1.0
        rew_hist, loss_hist = [], []

        while self.is_running:
            s, _ = self.env.reset()
            score = 0
            ep_trace = []
            
            s_in = torch.tensor(s, dtype=torch.float) if algo == 'DQN' else self.get_discrete(s)

            while True:
                self.socketio.sleep(0.015)
                if not self.is_running: break

                if algo == 'DQN': action = self.agent.get_action(s_in, epsilon)
                else: action = self.agent.choose_action(s_in)

                ns, _, term, trunc, _ = self.env.step(action)
                done = term or trunc
                
                p, v = ns
                r = self.reward_params['time'] + ((p+1.2)/1.8 * self.reward_params['height']) + (abs(v) * self.reward_params['speed'])
                if p >= 0.5: r += self.reward_params['goal']; done = True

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

                self.emit('render_frame', {'pos': float(p), 'vel': float(v)})
                score += float(r)
                
                if done:
                    if algo != 'DQN': 
                        if algo == 'TD_SARSA': self.agent.TD0_control_SARSA(ep_trace)
                        elif algo == 'TD_QLEARNING': self.agent.TD0_control_QLearning(ep_trace)
                        else: self.agent.first_visit_control(ep_trace)
                    break
            
            if algo == 'DQN' and epsilon > 0.05: epsilon *= 0.99
            episode += 1
            rew_hist.append(score)
            self.emit('update_stats', {'episode': episode, 'score': round(float(score), 1)})
