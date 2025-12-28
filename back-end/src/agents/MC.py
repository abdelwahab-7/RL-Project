import numpy as np
from collections import defaultdict
from Select_action import epsilon_greedy

class MC:
	def __init__(self, env, epsilon=0.1, gamma=0.9):
		self.env = env
		self.epsilon = epsilon
		self.gamma = gamma
		self.q = np.zeros((env.S, env.A))
		self.pi = np.ones((env.S, env.A)) / env.A
		self.V = np.zeros(env.S)
		self.returns = defaultdict(list)

	def choose_action(self, state_idx):
		return epsilon_greedy(
				q=self.q, 
				s0=state_idx, 
				epsilon=self.epsilon, 
				actions=self.env.actions
		)

	def first_visit_predict(self, episode):
		G = 0
		seen = {}
		for t, (state, _, _) in enumerate(episode):
				if state not in seen:
						seen[state] = t

		for t in range(len(episode) - 1, -1, -1):
				state, _, reward = episode[t]
				G = self.gamma * G + reward

				if seen[state] == t:
						self.returns[state].append(G)
						self.V[state] = np.mean(self.returns[state])

	def first_visit_control(self, episode):
		G = 0
		seen = {}
		for t, (state, action, _) in enumerate(episode):
				if (state, action) not in seen:
						seen[(state, action)] = t

		for t in range(len(episode) - 1, -1, -1):
				state, action, reward = episode[t]
				G = self.gamma * G + reward
				
				if seen[(state, action)] == t: 
						self.returns[(state, action)].append(G)
						self.q[state][action] = np.mean(self.returns[(state, action)]) 
						
						best_a = np.argmax(self.q[state])
						self.pi[state] = np.zeros(self.env.A)
						self.pi[state][best_a] = 1.0


	def every_visit_predict(self, episode):
		G = 0
		for t in range(len(episode) - 1, -1, -1):
				state, _, reward = episode[t]
				G = self.gamma * G + reward
				self.returns[state].append(G)
				self.V[state] = np.mean(self.returns[state])

	def every_visit_control(self, episode):
		G = 0
		for t in range(len(episode) - 1, -1, -1):
				state, action, reward = episode[t]
				G = self.gamma * G + reward

				self.returns[(state, action)].append(G)
				self.q[state][action] = np.mean(self.returns[(state, action)]) 
				
				best_a = np.argmax(self.q[state])
				self.pi[state] = np.zeros(self.env.A)
				self.pi[state][best_a] = 1.0
