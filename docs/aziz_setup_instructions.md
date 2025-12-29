# Aziz Supercomputer Setup Instructions (Using `uv`)

This document provides the step-by-step instructions for setting up the environment and running the DRL experiments on the Aziz Supercomputer using the `uv` package manager.

---

## One-Time Setup

These steps only need to be performed once.

### 1. Connect to KAU VPN

Use the Cisco AnyConnect client with the following settings:

| Setting | Value |
|:---|:---|
| Server | `vpn.kau.edu.sa` |
| Group | `King_Abdulaziz_university_VPN` |

### 2. Login to Aziz

```bash
ssh your_username@10.113.16.6
```

### 3. Install `uv` Package Manager

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or ~/.zshrc
```

### 4. Clone the Project Repository

```bash
git clone https://github.com/r3d-phd/qc-drl-framework.git
cd qc-drl-framework
```

### 5. Create Virtual Environment with `uv`

```bash
uv venv
source .venv/bin/activate
```

### 6. Install Dependencies

```bash
uv pip install -e .
```

This will install all dependencies defined in `pyproject.toml`.

---

## Running an Experiment

### 1. Modify the Configuration (Optional)

Edit `configs/experiment_config.yaml` to change hyperparameters or experiment settings:

```yaml
env:
  n_qubits: 5  # Number of qubits

training:
  num_episodes: 50000  # Number of training episodes
  batch_size: 512
```

### 2. Submit the Job to the PBS Scheduler

```bash
qsub scripts/run_experiment.pbs
```

### 3. Monitor the Job

Check the status of your job:

```bash
qstat -u your_username
```

View the live output log:

```bash
tail -f QRL_CSAC_SRCPO.o*
```

### 4. Analyze the Results

Once the job is complete:

- Trained models are saved in `models/`
- Logs and plots are in `results/`
- Use Jupyter notebooks or Python scripts to analyze the output data

---

## PBS Script (`scripts/run_experiment.pbs`)

```bash
#!/bin/bash
#PBS -N QRL_CSAC_SRCPO
#PBS -l select=1:ncpus=8:mem=64gb:ngpus=1
#PBS -l walltime=48:00:00
#PBS -q gpu
#PBS -j oe

# Load CUDA module
module load cuda/11.8

# Navigate to project directory
cd $PBS_O_WORKDIR

# Activate virtual environment
source .venv/bin/activate

# Run the experiment
python main.py --config configs/experiment_config.yaml
```

---

## Useful Commands

| Command | Description |
|:---|:---|
| `qsub script.pbs` | Submit a job |
| `qstat -u username` | Check job status |
| `qdel job_id` | Cancel a job |
| `qstat -Q` | Check queue availability |
| `nvidia-smi` | Check GPU status (on compute node) |

---

## Transferring Results to Local Machine

From your local machine:

```bash
# Single file
scp your_username@10.113.16.6:~/qc-drl-framework/results/model.pt ./

# Entire directory
scp -r your_username@10.113.16.6:~/qc-drl-framework/results/ ./results/

# Incremental sync (recommended for large directories)
rsync -avz your_username@10.113.16.6:~/qc-drl-framework/results/ ./results/
```

---

## Troubleshooting

| Issue | Solution |
|:---|:---|
| `uv: command not found` | Run `source ~/.bashrc` or reinstall `uv` |
| Job stuck in queue | Check queue status with `qstat -Q`, try a different queue |
| CUDA error | Ensure `module load cuda/11.8` is in your PBS script |
| Out of memory | Reduce `batch_size` or `replay_buffer_size` in config |
