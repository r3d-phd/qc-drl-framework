# src/agent/base_agent.py

class BaseAgent:
    """Base class for all DRL agents."""

    def __init__(self, config):
        self.config = config

    def select_action(self, state):
        """Selects an action given the current state."""
        raise NotImplementedError

    def update(self):
        """Updates the agent's policy."""
        raise NotImplementedError

    def save(self, path):
        """Saves the agent's model."""
        raise NotImplementedError

    def load(self, path):
        """Loads the agent's model."""
        raise NotImplementedError
