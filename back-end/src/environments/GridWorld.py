import numpy as np
import random

class GridWorld:
    def __init__(self, N=5, M=5):
        self.N = N # Height (Rows)
        self.M = M # Width (Columns)
        self.S = self.N * self.M
        self.A = 4 
        self.actions = [0, 1, 2, 3] 
        self.action_names = ['^', '>', 'v', '<']
        
        # Cartesian: (x, y) = (Column, Row)
        self.start_pos = (0, 0)
        self.goal_pos = (self.M - 1, self.N - 1)  # Goal is (Width-1, Height-1)    
        
        self.traps = set()
        num_traps = int(self.S * 0.1) 
        
        # Generate states as (x, y)
        all_states = [(x, y) for x in range(self.M) for y in range(self.N)]
        
        if (0,0) in all_states: all_states.remove((0,0))
        if self.goal_pos in all_states: all_states.remove(self.goal_pos)
            
        self.traps = set(random.sample(all_states, num_traps))

    def reset(self):
        while True:
            # Random X (0 to Width), Random Y (0 to Height)
            x = random.randint(0, self.M - 1)
            y = random.randint(0, self.N - 1)
            candidate = (x, y)
            
            if candidate != self.goal_pos and candidate not in self.traps:
                self.agent_pos = candidate
                break
                
        return self._get_state_index()

    def step(self, action):
        # Unpack as (x, y)
        x, y = self.agent_pos
        cur_state_index = self._get_state_index()
        
        # 0: Up (y decreases)
        if action == 0:
            y = max(y - 1, 0)
        # 1: Right (x increases)
        elif action == 1:
            x = min(x + 1, self.M - 1)
        # 2: Down (y increases)
        elif action == 2:
            y = min(y + 1, self.N - 1)
        # 3: Left (x decreases)
        elif action == 3:
            x = max(x - 1, 0)
            
        self.agent_pos = (x, y)
        new_state_index = self._get_state_index()
        
        if self.agent_pos == self.goal_pos:
            return new_state_index, 100, True 
        elif self.agent_pos in self.traps:
            return new_state_index, -20, True 
        elif cur_state_index == new_state_index:
          return new_state_index, -20, False
        
        return new_state_index, -5, False 

    def _get_state_index(self):
        # Standard flattening: Row * Width + Col
        # Since our state is (x, y), Row is y and Col is x
        return self.agent_pos[1] * self.M + self.agent_pos[0]

    def get_grid_layout(self):
        # Numpy is always (Row, Col) -> (Height, Width)
        layout = np.zeros((self.N, self.M))
        
        # Map our Cartesian traps (x, y) to Matrix indices [y][x]
        for x, y in self.traps:
            layout[y][x] = 1
            
        # Map Goal
        gx, gy = self.goal_pos
        layout[gy][gx] = 2
        
        return layout.tolist()
