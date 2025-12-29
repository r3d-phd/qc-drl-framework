# src/quantum_env/base_env.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np

class BaseQuantumEnv(gym.Env):
    """Base class for quantum environments."""
    metadata = {"render_modes": ["human"]}

    def __init__(self, n_qubits, config):
        super().__init__()
        self.n_qubits = n_qubits
        self.config = config

        # Define action and observation space
        # They must be defined as gymnasium.spaces objects
        # Example: 
        # self.action_space = spaces.Box(low=-1, high=1, shape=(self.n_qubits,), dtype=np.float32)
        # self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_qubits, 2), dtype=np.float32)

    def step(self, action):
        raise NotImplementedError

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        raise NotImplementedError

    def render(self, mode=\"human\"):
        pass

    def close(self):
        pass
