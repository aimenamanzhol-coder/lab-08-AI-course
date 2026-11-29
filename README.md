# Lab 08 — The Learner That Remembers

## Overview

ShopLearn is a command-line reinforcement learning
application for inventory management.

The program implements persistent Q-learning training,
checkpoint restoration, policy evaluation and comparison
of three inventory ordering strategies.

The supplied lab08_core.py is used without modification.

## Requirements

- Python 3.12
- Git
- NumPy 2.2.6
- pytest 8.3.5

No API key or GPU is required.

## Installation

Clone the repository:

```bash
git clone https://github.com/aimenamanzhol-coder/lab-08-AI-course.git
cd lab-08-AI-course
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Help

```bash
python -m shoplearn --help
```

### Train a new learner

```bash
python -m shoplearn train --fee 300 --days 1000 --seed 0 --out checkpoint.json
```

The program trains an inventory ordering policy and saves
the complete learning state.

### Resume training

```bash
python -m shoplearn train --fee 300 --days 2000 --seed 0 --resume checkpoint.json --out checkpoint.json
```

The days argument specifies additional training days,
not the total number of days.

Training continues without replaying earlier experience.
The fee and seed must match the saved checkpoint.

Optional learning parameters:

| Argument | Default | Allowed values |
|---|---:|---|
| --alpha | 0.5 | Greater than 0, at most 1 |
| --half-life | 50 | Positive, including inf |
| --epsilon | 0.2 | Between 0 and 1 |

The discount factor is 0.95.

### Evaluate a checkpoint

```bash
python -m shoplearn evaluate checkpoint.json
```

The command returns a JSON object containing:

- days_trained
- fee
- seed
- score
- optimum
- regret
- policy
- q_sha256

The score is the exact expected discounted return
of the learned greedy policy.

### Compare the three strategies

```bash
python -m shoplearn compare --fee 300 --days 3000 --n-seeds 3
```

The comparison includes:

- Order-up-to sweep
- Value iteration
- Q-learning

All strategies use the same shop configuration
and scoring rule.

The output includes scores, regret, variability,
environment steps, backups and execution time.
Execution time may vary between runs.

## Checkpoint format

Checkpoints use JSON with a format version and
SHA-256 checksum.

The saved state contains:

- Q-table
- State-action visit counts
- Total training days
- Learning parameters
- Current inventory and episode state
- Environment random generator state
- Agent random generator state

Illegal Q-table entries are restored as negative infinity.

This allows training to continue in a different process
without repeating earlier days.

## Error handling

The program validates command-line arguments and
checkpoint files.

Missing or damaged checkpoints, invalid arguments
and incompatible resume settings produce error messages
and non-zero exit codes instead of Python tracebacks.

## Project structure

```text
lab08_core.py
requirements.txt
README.md
DESIGN.md
shoplearn/
    __init__.py
    __main__.py
    learners.py
    training.py
    checkpoint.py
tests/
    test_shoplearn.py
.github/
    workflows/
        ci.yml
```

## Testing

Run all automated tests:

```bash
python -m pytest -v
```

The test suite covers:

- Bellman backup
- Epsilon-greedy action selection
- Q-learning updates
- Checkpoint restoration
- Bitwise equality after resumed training
- Separate-process training sessions
- Reference policy comparison
- Invalid arguments
- Missing and damaged checkpoints
- Resume parameter mismatches
- Strategy comparison

All 24 automated tests passed during local testing.

## Continuous integration

GitHub Actions automatically installs the dependencies
and runs the test suite on every push and pull request.

The workflow uses Ubuntu and Python 3.12.

## Limitations

The environment is a synthetic inventory management model.
The results should not be interpreted as forecasts for
a real retail business.

Checkpoint files and virtual environments should not
be committed to the repository.

## Course

CSS4007 — Artificial Intelligence

Narxoz University

Assignment 8 — Reinforcement Learning
