# main.py

import yaml
import torch
import numpy as np
import argparse

from src.quantum_env import MultiQubitEnv
from src.agent import CSAC
from src.agent.srcpo import SRCPO
from src.utils import ReplayBuffer

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Initialize environment
    env = MultiQubitEnv(config['env']['n_qubits'], config['env'])

    # Initialize agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    csac_agent = CSAC(state_dim, action_dim, max_action, config['agent'])
    agent = SRCPO(csac_agent, config['srcpo'])

    # Initialize replay buffer
    replay_buffer = ReplayBuffer(state_dim, action_dim)

    # Training loop
    for episode in range(config['training']['num_episodes']):
        state, _ = env.reset()
        episode_reward = 0
        episode_cost = 0

        for t in range(config['training']['max_steps_per_episode']):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # Define a cost function (e.g., based on some constraint violation)
            cost = 0.0 # Placeholder for actual cost

            replay_buffer.add(state, action, next_state, reward, cost, float(terminated or truncated))
            state = next_state
            episode_reward += reward
            episode_cost += cost

            if len(replay_buffer.storage) > config['training']['batch_size']:
                agent.update(replay_buffer, config['training']['batch_size'])

            if terminated or truncated:
                break

        print(f"Episode {episode}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f}, Fidelity={info['fidelity']:.3f}")

    # Save the final model
    agent.save("models/final_agent")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    args = parser.parse_args()
    main(args.config)
