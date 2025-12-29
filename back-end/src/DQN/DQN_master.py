import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from DQN.Std_QN import QN 
from Replay_buffer import Replay_Buffer

class DQN:
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99, buffer_size=int(1e5), batch_size=64):
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.gamma = gamma
        self.memory = Replay_Buffer(buffer_size)
        
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        self.policy_QN = QN(state_dim, action_dim).to(self.device)
        self.target_QN = QN(state_dim, action_dim).to(self.device)

        self.target_QN.load_state_dict(self.policy_QN.state_dict()) 
        self.target_QN.eval() 

        self.optimizer = optim.Adam(self.policy_QN.parameters(), lr=lr)

    def get_action(self, state_tensor, epsilon):
        state_tensor = state_tensor.to(self.device)
        return self.policy_QN.eps_action(state_tensor, epsilon)

    def train(self):
        if self.memory.buffer_size() < self.batch_size:
            return

        s, a, r, s_, term = self.memory.iid_sample(self.batch_size)

        s = torch.tensor(s, dtype=torch.float).to(self.device)
        a = torch.tensor(a, dtype=torch.long).to(self.device)
        s_ = torch.tensor(s_, dtype=torch.float).to(self.device)
        r = torch.tensor(r, dtype=torch.float).to(self.device).unsqueeze(1)
        term = torch.tensor(term, dtype=torch.float).to(self.device).unsqueeze(1)

        q_out = self.policy_QN(s)
        
        if len(a.shape) == 1:
            a = a.unsqueeze(1)
        q_a = q_out.gather(1, a)
        
        with torch.no_grad():
            q_prime_out = self.target_QN(s_)
            max_q_prime = q_prime_out.max(1)[0].unsqueeze(1)

            target = r + self.gamma * max_q_prime * (1 - term)

        loss = F.smooth_l1_loss(q_a, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target_network(self):
        self.target_QN.load_state_dict(self.policy_QN.state_dict())
