from flask_socketio import Namespace
import numpy as np
import torch
import random
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from DQN.DQN_master import DQN 
from MC import MC
from TD import TD
from utils.visualizer import generate_dashboard 

class BreakoutNS(Namespace):
    def __init__(self, namespace, socketio):
        super().__init__(namespace)
        self.socketio = socketio
        self.is_running = False
        self.reward_params = {'brick': 1.0, 'paddle': 0.1, 'death': -10.0}
        self.POS_BINS = np.linspace(0, 1.0, 6)

    # Mock Env for Tabular agents to read state size
    class MockEnv:
        def __init__(self): 
            self.S = 7*7*2*2*7 
            self.A = 3 
            self.actions = [0,1,2]

    def on_connect(self): 
        print("✅ Breakout Connected")

    def on_disconnect(self): 
        self.is_running = False

    def on_update_rewards(self, data):
        self.reward_params = {
            'brick': float(data.get('brick', 1.0)), 
            'paddle': float(data.get('paddle', 0.1)), 
            'death': float(data.get('death', -10.0))
        }

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        algo = data.get('algo', 'DQN')
        self.mock_env = self.MockEnv()
        
        if algo == 'DQN': self.agent = DQN(state_dim=5, action_dim=3, lr=0.001)
        elif 'MC' in algo: self.agent = MC(self.mock_env, epsilon=0.1)
        elif 'TD' in algo: self.agent = TD(self.mock_env, epsilon=0.1)
        
        self.socketio.start_background_task(self.run_loop, algo)

    def reset_game(self):
        # Reset Logic
        return {
            'paddle_x': 0.4, 'ball_x': 0.5, 'ball_y': 0.6,
            'ball_vx': random.choice([-0.02, 0.02]), 'ball_vy': 0.03,
            'bricks': [{'x': c*0.125, 'y': r*0.05+0.1, 'w': 0.125, 'h': 0.05, 'active': True} for r in range(5) for c in range(8)]
        }

    def get_discrete(self, gs):
        # 5D Binning
        return np.digitize(gs['ball_x'], self.POS_BINS) + \
               (np.digitize(gs['ball_y'], self.POS_BINS)*7) + \
               (np.digitize(gs['paddle_x'], self.POS_BINS)*49) + \
               ((0 if gs['ball_vx']<0 else 1)*343) + \
               ((0 if gs['ball_vy']<0 else 1)*686)

    def run_loop(self, algo):
        episode, epsilon = 0, 1.0
        rew_hist, loss_hist = [], []

        while self.is_running:
            gs = self.reset_game()
            score = 0
            ep_trace = []
            
            raw_s = [gs['ball_x'], gs['ball_y'], gs['ball_vx'], gs['ball_vy'], gs['paddle_x']]
            s_in = torch.tensor(raw_s, dtype=torch.float) if algo == 'DQN' else self.get_discrete(gs)

            while True:
                self.socketio.sleep(0.01)
                if not self.is_running: break
                
                if algo == 'DQN': action = self.agent.get_action(s_in, epsilon)
                else: action = self.agent.choose_action(s_in)

                # --- PHYSICS ENGINE ---
                if action == 0: gs['paddle_x'] = max(0, gs['paddle_x'] - 0.04)
                elif action == 2: gs['paddle_x'] = min(0.8, gs['paddle_x'] + 0.04)
                
                gs['ball_x'] += gs['ball_vx']
                gs['ball_y'] += gs['ball_vy']
                
                reward = 0
                # Walls
                if gs['ball_x']<=0 or gs['ball_x']>=1.0: gs['ball_vx'] *= -1
                if gs['ball_y']<=0: gs['ball_vy'] *= -1
                
                # Paddle Hit
                if 0.93 <= gs['ball_y'] <= 0.98 and abs(gs['ball_x'] - (gs['paddle_x']+0.1)) < 0.12:
                    gs['ball_vy'] *= -1; gs['ball_y'] = 0.92; reward = self.reward_params['paddle']
                
                # Bricks Hit
                for b in gs['bricks']:
                    if b['active'] and b['x'] < gs['ball_x'] < b['x']+b['w'] and b['y'] < gs['ball_y'] < b['y']+b['h']:
                        b['active'] = False; gs['ball_vy'] *= -1; reward = self.reward_params['brick']; break
                
                done = False
                if gs['ball_y'] > 1.0: reward = self.reward_params['death']; done = True
                
                # --- UPDATE & TRAIN ---
                raw_ns = [gs['ball_x'], gs['ball_y'], gs['ball_vx'], gs['ball_vy'], gs['paddle_x']]
                
                if algo == 'DQN':
                    ns_in = torch.tensor(raw_ns, dtype=torch.float)
                    self.agent.memory.insert((raw_s, action, reward, raw_ns, 1.0 if done else 0.0))
                    loss = self.agent.train()
                    if loss: loss_hist.append(loss if not hasattr(loss,'item') else loss.item())
                    if episode % 10 == 0: self.agent.update_target_network()
                    s_in = ns_in; raw_s = raw_ns
                else:
                    ns_in = self.get_discrete(gs)
                    ep_trace.append((s_in, action, reward))
                    s_in = ns_in

                self.emit('render_frame', {
                    'paddle_x': gs['paddle_x'], 
                    'ball': {'x': gs['ball_x'], 'y': gs['ball_y']}, 
                    'bricks': [b for b in gs['bricks'] if b['active']]
                })
                
                score += reward
                if done:
                    if algo != 'DQN':
                         if algo == 'TD_QLEARNING': self.agent.TD0_control_QLearning(ep_trace)
                         elif algo == 'TD_SARSA': self.agent.TD0_control_SARSA(ep_trace)
                         else: self.agent.first_visit_control(ep_trace)
                    break
            
            if algo == 'DQN' and epsilon > 0.05: epsilon *= 0.99
            episode += 1
            rew_hist.append(score)
            
            # Dashboard
            if episode % 2 == 0:
                try:
                    img = generate_dashboard('breakout', rew_hist[-100:], loss_hist[-200:], None)
                    self.emit('dashboard_update', {'image': img})
                except: pass
            
            self.emit('update_stats', {'episode': episode, 'score': round(score, 1)})
