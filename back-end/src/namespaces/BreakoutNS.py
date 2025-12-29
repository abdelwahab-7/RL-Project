from flask_socketio import Namespace
import numpy as np
import torch
import random
import sys, os
import matplotlib.pyplot as plt

# Fix Font Warnings
plt.rcParams['font.family'] = 'DejaVu Sans' 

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
        
        # --- Default Hyperparameters ---
        self.hyperparams = {'alpha': 0.1, 'gamma': 0.99, 'epsilon': 1.0}
        
        # Binning for Tabular State
        self.POS_BINS = np.linspace(0, 1.0, 6)

    # Mock Env for Tabular agents to read state size
    class MockEnv:
        def __init__(self): 
            # State Space: BallX(7) * BallY(7) * PaddleX(7) * VX(2) * VY(2) = 1372
            self.S = 7*7*7*2*2 
            self.A = 3 
            self.actions = [0,1,2]

    def on_connect(self): print("✅ Breakout Connected")
    def on_disconnect(self): self.is_running = False
    
    # --- Stop Command ---
    def on_stop_sim(self):
        print("🛑 Stopping Breakout...")
        self.is_running = False

    def on_update_rewards(self, data):
        self.reward_params = {
            'brick': float(data.get('brick', 1.0)), 
            'paddle': float(data.get('paddle', 0.1)), 
            'death': float(data.get('death', -10.0))
        }

    # --- Hyperparameter Listener ---
    def on_update_params(self, data):
        self.hyperparams['alpha'] = float(data.get('alpha', 0.1))
        self.hyperparams['gamma'] = float(data.get('gamma', 0.99))
        self.hyperparams['epsilon'] = float(data.get('epsilon', 1.0))
        
        if hasattr(self, 'agent') and self.agent:
            if hasattr(self.agent, 'alpha'): self.agent.alpha = self.hyperparams['alpha']
            if hasattr(self.agent, 'gamma'): self.agent.gamma = self.hyperparams['gamma']
            if hasattr(self.agent, 'epsilon'): self.agent.epsilon = self.hyperparams['epsilon']
            
        print(f"🎛️ Breakout Params Updated: {self.hyperparams}")

    def on_start_sim(self, data):
        if self.is_running: return
        self.is_running = True
        
        algo = data.get('algo', 'DQN')
        self.mock_env = self.MockEnv()
        
        # Initialize Agent
        if algo == 'DQN': 
            self.agent = DQN(state_dim=5, action_dim=3, lr=0.001)
        elif 'MC' in algo: 
            self.agent = MC(self.mock_env, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'])
        elif 'TD' in algo: 
            self.agent = TD(self.mock_env, epsilon=self.hyperparams['epsilon'], gamma=self.hyperparams['gamma'], alpha=self.hyperparams['alpha'])
        
        self.socketio.start_background_task(self.run_loop, algo)

    def reset_game(self):
        return {
            'paddle_x': 0.4, 'ball_x': 0.5, 'ball_y': 0.6,
            'ball_vx': random.choice([-0.02, 0.02]), 'ball_vy': 0.03,
            'bricks': [{'x': c*0.125, 'y': r*0.05+0.1, 'w': 0.125, 'h': 0.05, 'active': True} for r in range(5) for c in range(8)]
        }

    def get_discrete(self, gs):
        # 5D Binning: BallX, BallY, PaddleX, VX, VY
        return np.digitize(gs['ball_x'], self.POS_BINS) + \
               (np.digitize(gs['ball_y'], self.POS_BINS)*7) + \
               (np.digitize(gs['paddle_x'], self.POS_BINS)*49) + \
               ((0 if gs['ball_vx']<0 else 1)*343) + \
               ((0 if gs['ball_vy']<0 else 1)*686)

    def run_loop(self, algo):
        episode = 0
        rew_hist, loss_hist = [], []
        
        # --- 1. SETUP ANALYTICS DATA ---
        params_hist = {'alpha': [], 'gamma': [], 'epsilon': []}
        alpha_sensitivity = []

        while self.is_running:
            if not self.is_running: break

            gs = self.reset_game()
            score = 0.0
            ep_trace = []
            
            raw_s = [gs['ball_x'], gs['ball_y'], gs['ball_vx'], gs['ball_vy'], gs['paddle_x']]
            s_in = torch.tensor(raw_s, dtype=torch.float) if algo == 'DQN' else self.get_discrete(gs)

            while True:
                self.socketio.sleep(0.01)
                if not self.is_running: break
                
                # Dynamic Epsilon
                current_eps = self.hyperparams['epsilon']
                
                if algo == 'DQN': action = self.agent.get_action(s_in, current_eps)
                else: action = self.agent.choose_action(s_in)

                # --- PHYSICS ENGINE ---
                if action == 0: gs['paddle_x'] = max(0, gs['paddle_x'] - 0.04)
                elif action == 2: gs['paddle_x'] = min(0.8, gs['paddle_x'] + 0.04)
                
                gs['ball_x'] += gs['ball_vx']
                gs['ball_y'] += gs['ball_vy']
                
                reward = 0.0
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
                
                score += float(reward)
                if done:
                    if algo != 'DQN':
                         if algo == 'TD_QLEARNING': self.agent.TD0_control_QLearning(ep_trace)
                         elif algo == 'TD_SARSA': self.agent.TD0_control_SARSA(ep_trace)
                         else: self.agent.first_visit_control(ep_trace)
                    break
            
            # Auto-decay optional
            if algo == 'DQN' and self.hyperparams['epsilon'] > 0.05: 
                self.hyperparams['epsilon'] *= 0.99
            
            episode += 1
            rew_hist.append(score)
            
            # --- 2. UPDATE ANALYTICS ---
            params_hist['alpha'].append(self.hyperparams['alpha'])
            params_hist['gamma'].append(self.hyperparams['gamma'])
            params_hist['epsilon'].append(self.hyperparams['epsilon'])
            if episode % 10 == 0:
                alpha_sensitivity.append((self.hyperparams['alpha'], np.mean(rew_hist[-10:])))
            
            # Dashboard
            if episode % 2 == 0:
                try:
                    if algo != 'DQN': self.agent.Q = self.agent.q
                    # --- 3. PASS AGENT & DATA ---
                    img = generate_dashboard(
                        'breakout', 
                        rew_hist[-100:], 
                        loss_hist[-200:], 
                        self.agent,  
                        {k:v[-100:] for k,v in params_hist.items()},
                        alpha_sensitivity[-50:]
                    )
                    self.emit('dashboard_update', {'image': img})
                    if algo != 'DQN': del self.agent.Q
                except Exception as e: print(f"Viz Error: {e}")
            
            self.emit('update_stats', {'episode': episode, 'score': round(float(score), 1)})
