import numpy as np
from collections import defaultdict
from Select_action import epsilon_greedy

class TD:
    def __init__(self, env, epsilon=0.1, gamma=0.9, alpha=0.1):
        self.env = env
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.q = np.zeros((env.S, env.A))
        self.pi = np.ones((env.S, env.A)) / env.A
        self.V = np.zeros(env.S)
        

    def choose_action(self, state_idx):
      return epsilon_greedy(
          q=self.q, 
					s0 = state_idx, 
					epsilon = self.epsilon, 
					actions = self.env.actions # Pass [0, 1, 2, 3]
			)

    def TD0_predict(self, episode):
      for t in range(len(episode) - 1): 
       state, _, reward  = episode[t]
       next_state, _, _ = episode[t + 1]

       self.V[state] += self.alpha * (reward + self.gamma * self.V[next_state] - self.V[state])

      term_state, _, term_reward = episode[-1]
      self.V[term_state] += self.alpha * (term_reward - self.V[term_state])


    def TD0_control_SARSA(self, episode):
      for t in range(len(episode) - 1):
        state, action, reward = episode[t]
        next_state, next_action, _ = episode[t + 1]

        self.q[state][action] += self.alpha * ((reward + self.gamma * self.q[next_state][next_action]) - self.q[state][action])

        best_a = np.argmax(self.q[state])
        self.pi[state] = np.zeros(self.env.A)
        self.pi[state][best_a] = 1.0

      term_state, term_action, term_reward = episode[-1]
      self.q[term_state][term_action] += self.alpha * (term_reward - self.q[term_state][term_action])
      best_a = np.argmax(self.q[term_state])
      self.pi[term_state] = np.zeros(self.env.A)
      self.pi[term_state][best_a] = 1.0



    def TD0_control_QLearning(self, episode):
      for t in range(len(episode) - 1):
        state, action, reward = episode[t]
        next_state, _, _ = episode[t + 1]

        best_q_next = np.max(self.q[next_state])
        self.q[state][action] += self.alpha * ((reward + self.gamma * best_q_next) - self.q[state][action])

        best_a = np.argmax(self.q[state])
        self.pi[state] = np.zeros(self.env.A)
        self.pi[state][best_a] = 1.0


      term_state, term_action, term_reward = episode[-1]
      self.q[term_state][term_action] += self.alpha * (term_reward - self.q[term_state][term_action])
      best_a = np.argmax(self.q[term_state])
      self.pi[term_state] = np.zeros(self.env.A)
      self.pi[term_state][best_a] = 1.0


    
  
