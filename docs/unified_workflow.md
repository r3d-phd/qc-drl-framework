# Unified Development Workflow: RTX 2070 + Aziz Supercomputer

This document describes the integrated workflow for developing and running experiments using your local RTX 2070 GPU and the Aziz Supercomputer, with `uv` as the package manager.

---

## Overview

The workflow is designed to maximize productivity by using the right hardware for the right task:

| Task | Hardware | Config File |
|:---|:---|:---|
| Code development & debugging | RTX 2070 (Local) | `configs/local_config.yaml` |
| Quick sanity checks (1-3 qubits) | RTX 2070 (Local) | `configs/local_config.yaml` |
| Full-scale training (5+ qubits) | Aziz Supercomputer | `configs/experiment_config.yaml` |
| Hyperparameter sweeps | Aziz Supercomputer | `configs/experiment_config.yaml` |
| Publication-ready experiments | Aziz Supercomputer | `configs/experiment_config.yaml` |

---

## 1. Environment Setup with `uv`

`uv` is a fast, Rust-based Python package manager that provides superior dependency resolution and reproducibility. [1]

### Install `uv` (One-Time)

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### Create Project Environment

```bash
cd qc-drl-framework

# Create virtual environment
uv venv

# Activate it
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies from pyproject.toml
uv pip install -e .
```

### Key `uv` Commands

| Command | Description |
|:---|:---|
| `uv venv` | Create a new virtual environment |
| `uv pip install <pkg>` | Install a package |
| `uv pip install -e .` | Install project in editable mode |
| `uv pip compile pyproject.toml -o requirements.txt` | Generate locked requirements |
| `uv pip sync requirements.txt` | Sync environment to exact versions |
| `uv pip list` | List installed packages |

---

## 2. Local Development (RTX 2070)

### Configuration: `configs/local_config.yaml`

```yaml
hardware:
  device: "cuda"
  mixed_precision: true

experiment:
  name: "local_dev_test"
  qubits: 3
  episodes: 1000
  batch_size: 128

agent:
  replay_buffer_size: 100000
```

### Running Locally

```bash
# Activate environment
source .venv/bin/activate

# Run with local config
python main.py --config configs/local_config.yaml
```

### Best Practices for Local Development

1. **Use smaller system sizes** (2-3 qubits) for faster iteration.
2. **Enable mixed precision** for 2x speedup and lower VRAM usage.
3. **Reduce episode count** for quick sanity checks.
4. **Monitor GPU usage** with `nvidia-smi`.

---

## 3. Full-Scale Training (Aziz Supercomputer)

### Configuration: `configs/experiment_config.yaml`

```yaml
hardware:
  device: "cuda"
  mixed_precision: true

env:
  n_qubits: 5

training:
  batch_size: 512
  num_episodes: 50000
```

### Submitting Jobs to Aziz

1. **Connect to VPN:**
   ```bash
   # Use Cisco AnyConnect
   # Server: vpn.kau.edu.sa
   ```

2. **SSH into Aziz:**
   ```bash
   ssh your_username@10.113.16.6
   ```

3. **Navigate to project:**
   ```bash
   cd qc-drl-framework
   source .venv/bin/activate
   ```

4. **Submit job:**
   ```bash
   qsub scripts/run_experiment.pbs
   ```

5. **Monitor job:**
   ```bash
   qstat -u your_username
   ```

### PBS Script (`scripts/run_experiment.pbs`)

```bash
#!/bin/bash
#PBS -N QRL_CSAC_SRCPO
#PBS -l select=1:ncpus=8:mem=64gb:ngpus=1
#PBS -l walltime=48:00:00
#PBS -q gpu
#PBS -j oe

module load cuda/11.8

cd $PBS_O_WORKDIR
source .venv/bin/activate

python main.py --config configs/experiment_config.yaml
```

---

## 4. Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        DEVELOPMENT WORKFLOW                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   ┌──────────────┐                          ┌──────────────────┐        │
│   │   DEVELOP    │                          │   FULL TRAINING  │        │
│   │  (RTX 2070)  │                          │     (AZIZ)       │        │
│   └──────┬───────┘                          └────────┬─────────┘        │
│          │                                           │                   │
│          ▼                                           ▼                   │
│   ┌──────────────┐      ┌──────────────┐    ┌──────────────────┐        │
│   │ Write Code   │ ──▶  │   Git Push   │ ──▶│   Git Pull       │        │
│   └──────────────┘      └──────────────┘    └────────┬─────────┘        │
│          │                                           │                   │
│          ▼                                           ▼                   │
│   ┌──────────────┐                          ┌──────────────────┐        │
│   │ Test Locally │                          │  Submit PBS Job  │        │
│   │ (3 qubits,   │                          │  (5+ qubits,     │        │
│   │  1K episodes)│                          │   50K episodes)  │        │
│   └──────┬───────┘                          └────────┬─────────┘        │
│          │                                           │                   │
│          ▼                                           ▼                   │
│   ┌──────────────┐                          ┌──────────────────┐        │
│   │   Debug &    │                          │  Monitor & Wait  │        │
│   │   Iterate    │                          │                  │        │
│   └──────────────┘                          └────────┬─────────┘        │
│                                                      │                   │
│                                                      ▼                   │
│                                             ┌──────────────────┐        │
│                                             │ Analyze Results  │        │
│                                             │ (Jupyter/Python) │        │
│                                             └──────────────────┘        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Synchronizing Code Between Local and Aziz

Use Git to keep code synchronized:

```bash
# On local machine (after making changes)
git add .
git commit -m "Implemented SRCPO safety layer"
git push origin main

# On Aziz (before running experiments)
git pull origin main
```

---

## 6. Transferring Results from Aziz to Local

```bash
# From your local machine
scp -r your_username@10.113.16.6:~/qc-drl-framework/results/ ./results/

# Or use rsync for incremental sync
rsync -avz your_username@10.113.16.6:~/qc-drl-framework/results/ ./results/
```

---

## 7. Troubleshooting

| Issue | Solution |
|:---|:---|
| CUDA out of memory (local) | Reduce `batch_size` or `n_qubits` in config |
| Job stuck in queue (Aziz) | Check queue status with `qstat -Q` |
| Dependency conflict | Run `uv pip compile pyproject.toml -o requirements.txt` to regenerate lock file |
| Slow training (local) | Enable `mixed_precision: true` in config |

---

## References

[1]: [uv: An extremely fast Python package installer](https://github.com/astral-sh/uv)
