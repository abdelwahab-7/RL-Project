import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class QN(nn.Module):
  def __init__(self, input_dim, out_dim):
    super(QN, self).__init__()
    
    self.h1 = nn.Linear(input_dim, 128)
    self.h2 = nn.Linear(128, 128)
    self.h3 = nn.Linear(128, out_dim)

  def forward(self, x):
    x = F.relu(self.h1(x))
    x = F.relu(self.h2(x))
    x = self.h3(x)
    return x

  def eps_action(self, obs, epsilon):
    out = self.forward(obs)
    if random.random() < epsilon:
      return random.randint(0, out.shape[0] - 1)
    else :
      return out.argmax().item()

   


