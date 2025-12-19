import numpy as np


def epsilon_greedy(q, s0, actions, epsilon=0.1):
  state = s0
  if np.random.rand() < epsilon:
    action = np.random.choice(actions)
  else :
    action = np.argmax(q[state])

  return action

