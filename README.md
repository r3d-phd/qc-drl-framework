# Autonomous Mitigation of Correlated Noise in Multi-Qubit Systems using DRL

This repository contains the complete codebase for the PhD research project focused on developing an Intelligent Quantum Firmware for autonomous quantum control.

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

### 3. Run a Test Experiment

```bash
# Local (RTX 2070)
python main.py --config configs/local_config.yaml

# Aziz Supercomputer
qsub scripts/run_experiment.pbs
```

---

## Project Structure

```
code/
├── configs/
│   ├── experiment_config.yaml   # Full-scale training (Aziz)
│   └── local_config.yaml        # Local development (RTX 2070)
├── docs/
│   ├── aziz_setup_instructions.md
│   ├── local_rtx2070_setup.md
│   └── unified_workflow.md
├── scripts/
│   └── run_experiment.pbs       # PBS job script for Aziz
├── src/
│   ├── agent/
│   │   ├── base_agent.py
│   │   ├── csac.py              # CSAC implementation
│   │   └── srcpo.py             # SRCPO safety layer
│   ├── quantum_env/
│   │   ├── base_env.py
│   │   └── multi_qubit_env.py   # QuTiP-based environment
│   └── utils/
│       └── replay_buffer.py
├── main.py                      # Main training script
└── pyproject.toml               # Project configuration (uv)
```

---

## Core Components

### `src/quantum_env`

Implements the digital twin of the multi-qubit system. It uses QuTiP to simulate quantum dynamics, including realistic noise models (T1, T2, crosstalk). The environment is compliant with the Gymnasium API.

### `src/agent`

Contains the core DRL algorithms:

| Module | Description |
|:---|:---|
| `csac.py` | Conservative Soft Actor-Critic (CSAC) agent |
| `srcpo.py` | Spectral-Risk-Constrained Policy Optimization (SRCPO) safety layer |
| `sage.py` | SAGE hierarchical learning framework (Phase 2) |

### `scripts`

Contains the necessary scripts to run experiments on the Aziz Supercomputer, including PBS job submission templates.

### `configs`

Holds YAML files that define the hyperparameters and settings for different experimental runs.

---

## Development Workflow

This project uses a hybrid development workflow:

| Task | Hardware | Config File |
|:---|:---|:---|
| Code development & debugging | RTX 2070 (Local) | `configs/local_config.yaml` |
| Quick sanity checks (1-3 qubits) | RTX 2070 (Local) | `configs/local_config.yaml` |
| Full-scale training (5+ qubits) | Aziz Supercomputer | `configs/experiment_config.yaml` |

See [docs/unified_workflow.md](docs/unified_workflow.md) for the complete workflow guide.

---

## Documentation

| Document | Description |
|:---|:---|
| [Unified Workflow](docs/unified_workflow.md) | Complete development workflow guide |
| [Local Setup (RTX 2070)](docs/local_rtx2070_setup.md) | Local GPU setup instructions |
| [Aziz Setup](docs/aziz_setup_instructions.md) | Supercomputer setup instructions |

---

## Package Management with `uv`

This project uses `uv` for fast, reproducible dependency management.

### Key Commands

| Command | Description |
|:---|:---|
| `uv venv` | Create a new virtual environment |
| `uv pip install -e .` | Install project in editable mode |
| `uv pip install <pkg>` | Install a package |
| `uv pip list` | List installed packages |

---

## Hardware Requirements

| Environment | GPU | VRAM | Use Case |
|:---|:---|:---:|:---|
| Local | RTX 2070 | 8 GB | Development, debugging, small experiments |
| Aziz | V100/A100 | 16-80 GB | Full-scale training, publication results |

---

## License

MIT License
