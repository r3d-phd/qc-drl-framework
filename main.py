# main.py

import yaml
import torch
import numpy as np
import argparse
import os
import subprocess

from src.quantum_env import MultiQubitEnv
from src.agent import CSAC
from src.agent.srcpo import SRCPO
from src.utils import ReplayBuffer

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Create results directory
    results_dir = os.path.join("results", config['experiment']['name'])
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "training.log")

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
    with open(log_path, "w") as log_file:
        for episode in range(config['training']['num_episodes']):
            state, _ = env.reset()
            episode_reward = 0
            episode_cost = 0

            for t in range(config['training']['max_steps_per_episode']):
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                cost = 0.0 # Placeholder

                replay_buffer.add(state, action, next_state, reward, cost, float(terminated or truncated))
                state = next_state
                episode_reward += reward
                episode_cost += cost

                if len(replay_buffer.storage) > config['training']['batch_size']:
                    agent.update(replay_buffer, config['training']['batch_size'])

                if terminated or truncated:
                    break
            
            log_line = f"Episode {episode}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f}, Fidelity={info['fidelity']:.3f}"
            print(log_line)
            log_file.write(log_line + "\n")

    # Save the final model
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    agent.save(f"{model_dir}/final_agent_{config['experiment']['name']}")

    # Record feedback
    feedback_command = [
        "python", "scripts/record_feedback.py",
        "--name", config['experiment']['name'],
        "--log", log_path,
        "--config", config_path
    ]
    subprocess.run(feedback_command)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    args = parser.parse_args()
    main(args.config)
