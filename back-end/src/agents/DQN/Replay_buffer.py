import numpy as np
import collections 
import random


class Replay_Buffer:
  def __init__(self, buffer_size=1e6):
    self.buffer = collections.deque(maxlen=int(buffer_size))
     
  def insert(self, transi):
    self.buffer.append(transi)
     
  def iid_sample(self, batch_size):
    batch = random.sample(self.buffer, batch_size)
    states, actions, rewards, states_prime, terms = zip(*batch)
    return np.array(states), np.array(actions), np.array(rewards), np.array(states_prime), np.array(terms)
   
  def buffer_size(self):
    return len(self.buffer)


