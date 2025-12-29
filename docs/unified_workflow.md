# Unified GitHub-Centric Workflow: RTX 2070 + Aziz Supercomputer

This document describes the integrated, GitHub-centric workflow for developing, running experiments, and recording results using your local RTX 2070 GPU and the Aziz Supercomputer.

---

## Overview

The workflow is designed around a central GitHub repository, which acts as the single source of truth for code and a repository for experiment results.

| Task | Hardware | Config File | Feedback Mechanism |
|:---|:---|:---|:---|
| Code development & debugging | RTX 2070 (Local) | `configs/local_config.yaml` | Manual `git push` |
| Quick sanity checks (1-3 qubits) | RTX 2070 (Local) | `configs/local_config.yaml` | Automated `git push` to new branch |
| Full-scale training (5+ qubits) | Aziz Supercomputer | `configs/experiment_config.yaml` | Automated `git push` to new branch |

---

## 1. Environment Setup with `uv`

### Install `uv` (One-Time)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Clone and Setup Project

```bash
# Clone the repository
git clone https://github.com/r3d-phd/qc-drl-framework.git
cd qc-drl-framework

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -e .
```

---

## 2. Development and Experimentation Cycle

### Step 1: Pull Latest Changes

Before starting work, always pull the latest changes from the `main` branch:

```bash
git checkout main
git pull origin main
```

### Step 2: Local Development (RTX 2070)

1.  **Create a new branch** for your feature or bugfix:
    ```bash
    git checkout -b feature/my-new-feature
    ```

2.  **Write and test code** locally using `configs/local_config.yaml`.

3.  **Commit and push** your changes:
    ```bash
    git add .
    git commit -m "feat: Implement new feature"
    git push --set-upstream origin feature/my-new-feature
    ```

### Step 3: Run Full Experiment (Aziz or Local)

Run the main training script. This will automatically trigger the feedback script upon completion.

```bash
# On Aziz (via PBS script)
qsub scripts/run_experiment.pbs

# Or Locally
python main.py --config configs/experiment_config.yaml
```

### Step 4: Automated Feedback

After the experiment finishes, the `scripts/record_feedback.py` script will automatically:

1.  Parse the training log.
2.  Generate a `training_curve.png` plot.
3.  Create a `report.md` with summary metrics.
4.  Commit these artifacts to a **new branch** named `results/<experiment_name>`.
5.  Push the new branch to GitHub.

### Step 5: Review Results

1.  Go to the GitHub repository: [https://github.com/r3d-phd/qc-drl-framework](https://github.com/r3d-phd/qc-drl-framework)
2.  You will see a notification to **create a pull request** for the new `results/...` branch.
3.  Create the pull request to review the results.
4.  You can then merge the results into the `main` branch to archive them, or close the PR if the results are not needed.

---

## 3. Workflow Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                           GITHUB-CENTRIC WORKFLOW                           │
├───────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│   ┌──────────────┐      ┌──────────────┐      ┌──────────────────┐        │
│   │  Local Dev   │ ──▶  │   Git Push   │ ──▶  │  Aziz Training   │        │
│   │ (RTX 2070)   │      │ (feature/...)│      │   (via PBS)      │        │
│   └──────┬───────┘      └──────────────┘      └────────┬─────────┘        │
│          │                                            │                   │
│          ▼                                            ▼                   │
│   ┌──────────────┐                          ┌──────────────────┐        │
│   │  Run Test    │                          │ Experiment Ends  │        │
│   └──────┬───────┘                          └────────┬─────────┘        │
│          │                                            │                   │
│          ▼                                            ▼                   │
│   ┌──────────────────┐                      ┌──────────────────┐        │
│   │ Automated        │                      │ Automated        │        │
│   │ Feedback Script  │                      │ Feedback Script  │        │
│   └──────┬───────────┘                      └────────┬─────────┘        │
│          │                                            │                   │
│          └─────────────────┐   ┌────────────────────┘                   │
│                            │   │                                        │
│                            ▼   ▼                                        │
│                      ┌──────────────────┐                                 │
│                      │ New Branch       │                                 │
│                      │ (results/...)    │                                 │
│                      │ Pushed to GitHub │                                 │
│                      └────────┬─────────┘                                 │
│                               │                                           │
│                               ▼                                           │
│                      ┌──────────────────┐                                 │
│                      │ Create Pull      │                                 │
│                      │ Request & Review │                                 │
│                      └──────────────────┘                                 │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Best Practices

-   **Always pull before you push.**
-   **Keep your `main` branch clean.** Use feature branches for development.
-   **Review results via pull requests.** This keeps a clear history of all experiments.
-   **Delete merged `results` branches** after review to keep the repository tidy.
