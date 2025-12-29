'''
Automated script to record experiment feedback and push it to GitHub.

This script should be run after a training experiment is complete.
It performs the following actions:
1. Gathers key metrics and logs from the experiment.
2. Generates a summary plot of the training curve.
3. Creates a markdown report summarizing the results.
4. Commits the report and plot to a new branch in the GitHub repository.
'''

import os
import re
import argparse
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_git_root():
    """Get the root directory of the git repository."""
    return subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).strip().decode('utf-8')

def parse_log_file(log_path):
    """Parse the experiment log file to extract metrics."""
    rewards = []
    fidelities = []
    with open(log_path, 'r') as f:
        for line in f:
            if "Episode" in line:
                reward_match = re.search(r"Reward=([\-0-9.]+)", line)
                fidelity_match = re.search(r"Fidelity=([\-0-9.]+)", line)
                if reward_match:
                    rewards.append(float(reward_match.group(1)))
                if fidelity_match:
                    fidelities.append(float(fidelity_match.group(1)))
    return pd.DataFrame({'Episode': range(len(rewards)), 'Reward': rewards, 'Fidelity': fidelities})

def generate_plot(df, plot_path):
    """Generate and save a plot of the training curves."""
    sns.set_theme(style="darkgrid")
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot Reward
    color = 'tab:blue'
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward', color=color)
    ax1.plot(df['Episode'], df['Reward'], color=color, label='Reward')
    ax1.tick_params(axis='y', labelcolor=color)

    # Plot Fidelity on a second y-axis
    ax2 = ax1.twinx()
    color = 'tab:green'
    ax2.set_ylabel('Fidelity', color=color)
    ax2.plot(df['Episode'], df['Fidelity'], color=color, label='Fidelity')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, 1.0)

    fig.tight_layout()
    plt.title('Training Progress')
    plt.savefig(plot_path)
    plt.close()

def create_report(df, report_path, experiment_name, config_path):
    """Create a markdown report of the experiment results."""
    final_fidelity = df['Fidelity'].iloc[-1]
    avg_reward = df['Reward'].mean()

    with open(report_path, 'w') as f:
        f.write(f"# Experiment Report: {experiment_name}\n\n")
        f.write("## Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|:---|:---:|\n")
        f.write(f"| Final Fidelity | {final_fidelity:.4f} |\n")
        f.write(f"| Average Reward | {avg_reward:.2f} |\n")
        f.write(f"| Total Episodes | {len(df)} |\n\n")
        f.write("## Training Curve\n\n")
        f.write("![Training Curve](training_curve.png)\n\n")
        f.write("## Configuration\n\n")
        f.write("```yaml\n")
        with open(config_path, 'r') as config_file:
            f.write(config_file.read())
        f.write("\n```\n")

def main():
    parser = argparse.ArgumentParser(description="Record experiment feedback.")
    parser.add_argument("--name", type=str, required=True, help="Name of the experiment.")
    parser.add_argument("--log", type=str, required=True, help="Path to the experiment log file.")
    parser.add_argument("--config", type=str, required=True, help="Path to the experiment config file.")
    args = parser.parse_args()

    git_root = get_git_root()
    results_dir = os.path.join(git_root, "results", args.name)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Parse log and generate data
    df = parse_log_file(args.log)

    # 2. Generate plot
    plot_path = os.path.join(results_dir, "training_curve.png")
    generate_plot(df, plot_path)

    # 3. Create report
    report_path = os.path.join(results_dir, "report.md")
    create_report(df, report_path, args.name, args.config)

    # 4. Commit and push to GitHub
    branch_name = f"results/{args.name}"
    try:
        subprocess.run(['git', 'checkout', '-b', branch_name], check=True)
        subprocess.run(['git', 'add', results_dir], check=True)
        commit_message = f"feat: Add results for experiment '{args.name}'"
        subprocess.run(['git', 'commit', '-m', commit_message], check=True)
        subprocess.run(['git', 'push', '--set-upstream', 'origin', branch_name], check=True)
        print(f"\nSuccessfully pushed results to branch '{branch_name}'")
        # Optional: Create a pull request
        # subprocess.run(['gh', 'pr', 'create', '--title', commit_message, '--body', f'Results for {args.name}'], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during git operation: {e}")
        print("Attempting to switch back to main branch.")
        subprocess.run(['git', 'checkout', 'main'], check=True)
    finally:
        # Switch back to the main branch
        subprocess.run(['git', 'checkout', 'main'], check=True)

if __name__ == "__main__":
    main()
