# Autonomous Mitigation of Correlated Noise in Multi-Qubit Systems using DRL

This repository contains the complete codebase for the PhD research project focused on developing an Intelligent Quantum Firmware for autonomous quantum control. The workflow is centered around this GitHub repository, which serves as the single source of truth for code and a repository for all experiment results.

---

## Quick Start

### 1. Install `uv` Package Manager

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone and Setup

```bash
git clone https://github.com/r3d-phd/qc-drl-framework.git
cd qc-drl-framework
uv venv
source .venv/bin/activate
uv pip install -e .
```

### 3. Run an Experiment

```bash
# Local (RTX 2070)
python main.py --config configs/local_config.yaml

# Aziz Supercomputer
qsub scripts/run_experiment.pbs
```

After the experiment completes, results will be automatically pushed to a new branch on GitHub for review.

---

## GitHub-Centric Workflow

1.  **Pull Latest Code:** `git pull origin main`
2.  **Develop:** Create a feature branch and write code.
3.  **Run Experiment:** Execute `main.py` on your local machine or Aziz.
4.  **Automated Feedback:** The `scripts/record_feedback.py` script automatically commits results (log, plot, report) to a new `results/<experiment_name>` branch and pushes it to GitHub.
5.  **Review:** Create a pull request from the new branch to review and discuss the results.

See [docs/unified_workflow.md](docs/unified_workflow.md) for the complete workflow guide.

---

## Project Structure

```
code/
├── configs/              # Experiment configurations
├── docs/                 # Workflow and setup documentation
├── results/              # Experiment results (managed by git)
├── scripts/
│   ├── run_experiment.pbs  # PBS job script
│   └── record_feedback.py  # Automated feedback script
├── src/                  # Source code (agent, environment)
├── main.py               # Main training script
└── pyproject.toml        # Project configuration (uv)
```

---

## Core Components

| Component | Description |
|:---|:---|
| **`src/agent`** | CSAC and SRCPO DRL agent implementations |
| **`src/quantum_env`** | QuTiP-based digital twin of the multi-qubit system |
| **`scripts/record_feedback.py`** | Automatically generates reports and pushes results to GitHub |

---

## Documentation

| Document | Description |
|:---|:---|
| [Unified Workflow](docs/unified_workflow.md) | Complete GitHub-centric development workflow |
| [Local Setup (RTX 2070)](docs/local_rtx2070_setup.md) | Local GPU setup instructions |
| [Aziz Setup](docs/aziz_setup_instructions.md) | Supercomputer setup instructions |

---

## License

MIT License
