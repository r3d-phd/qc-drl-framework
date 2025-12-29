# Local RTX 2070 Setup Instructions (Using `uv`)

This document provides the step-by-step instructions for setting up the development environment on your local machine with an RTX 2070 GPU.

---

## Prerequisites

Before starting, ensure you have:

1. **NVIDIA Driver** (version 525+ recommended)
2. **CUDA Toolkit 11.8+**
3. **Python 3.10+**
4. **Git**

### Verify CUDA Installation

```bash
nvidia-smi
# Should show your RTX 2070 and CUDA version

nvcc --version
# Should show CUDA compiler version
```

---

## One-Time Setup

### 1. Install `uv` Package Manager

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or ~/.zshrc
```

### 2. Clone the Project Repository

```bash
git clone https://github.com/r3d-phd/qc-drl-framework.git
cd qc-drl-framework
```

### 3. Create Virtual Environment

```bash
uv venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
uv pip install -e .
```

### 5. Verify PyTorch CUDA Support

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}')"
```

Expected output:

```
CUDA available: True
Device: NVIDIA GeForce RTX 2070
```

---

## Running Experiments Locally

### Quick Test (Sanity Check)

```bash
python main.py --config configs/local_config.yaml
```

This runs a small-scale experiment (3 qubits, 1000 episodes) to verify everything works.

### Custom Configuration

Create or modify `configs/local_config.yaml`:

```yaml
hardware:
  device: "cuda"
  mixed_precision: true  # Enable for 2x speedup

experiment:
  name: "my_experiment"
  qubits: 2  # Start small
  episodes: 500

agent:
  replay_buffer_size: 50000  # Smaller for local

training:
  batch_size: 128  # Smaller batch for 8GB VRAM
```

---

## RTX 2070 Optimization Tips

### 1. Enable Mixed Precision Training

Mixed precision uses FP16 for most operations, reducing VRAM usage and increasing speed:

```yaml
hardware:
  mixed_precision: true
```

### 2. Monitor GPU Usage

Open a separate terminal and run:

```bash
watch -n 1 nvidia-smi
```

### 3. VRAM Budget Guidelines

| System Size | Estimated VRAM | Feasibility |
|:---|:---:|:---:|
| 2 qubits | ~2 GB | ✅ Easy |
| 3 qubits | ~3 GB | ✅ Easy |
| 4 qubits | ~4 GB | ✅ Comfortable |
| 5 qubits | ~6 GB | ⚠️ Tight |
| 6+ qubits | >8 GB | ❌ Use Aziz |

### 4. Reduce Batch Size if OOM

If you encounter "CUDA out of memory" errors:

```yaml
training:
  batch_size: 64  # Reduce from 128
```

### 5. Use Gradient Checkpointing for Larger Models

Add to your training code:

```python
from torch.utils.checkpoint import checkpoint
# Use checkpoint() for memory-intensive forward passes
```

---

## Development Workflow

### Typical Development Cycle

1. **Write/modify code** in your IDE
2. **Run quick test** with `python main.py --config configs/local_config.yaml`
3. **Debug** any issues using local GPU
4. **Commit changes** to Git
5. **Push to remote** for Aziz deployment

### Jupyter Notebook Development

For interactive development:

```bash
uv pip install jupyter
jupyter notebook
```

Then create notebooks in the `notebooks/` directory.

---

## Troubleshooting

| Issue | Solution |
|:---|:---|
| `CUDA out of memory` | Reduce `batch_size` or `n_qubits` |
| `torch.cuda.is_available()` returns `False` | Reinstall PyTorch with CUDA support |
| Slow training | Enable `mixed_precision: true` |
| `uv: command not found` | Run `source ~/.bashrc` |

### Reinstall PyTorch with CUDA

If PyTorch doesn't detect CUDA:

```bash
uv pip uninstall torch torchvision torchaudio
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Syncing with Aziz

After local development, push your changes:

```bash
git add .
git commit -m "Tested CSAC implementation locally"
git push origin main
```

Then on Aziz:

```bash
git pull origin main
qsub scripts/run_experiment.pbs
```
