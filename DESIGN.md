# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q-table | Saved | Contains the knowledge acquired during training. |
| State-action visit counts | Saved | Required to continue the learning rate schedule correctly. |
| Total training days | Saved | Tracks cumulative experience across sessions. |
| Delivery fee | Saved | Ensures that resumed training uses the same shop configuration. |
| Original seed | Saved | Identifies the original training configuration. |
| Alpha | Saved | Preserves the initial learning rate. |
| Half-life | Saved | Preserves the learning rate decay schedule. |
| Epsilon | Saved | Preserves the exploration probability. |
| Current inventory state | Saved | Allows training to continue from the correct state. |
| Environment state | Saved | Preserves the episode position and demand generator state. |
| Agent random generator state | Saved | Preserves the sequence of exploratory actions. |
| Legal action mask | Recomputed | Can be derived from the shop configuration. |
| Greedy policy | Recomputed | Can be extracted directly from the Q-table. |
| Policy score | Recomputed | Calculated using the supplied scoring function. |
| Optimal score | Recomputed | Calculated through value iteration. |
| Regret | Recomputed | Calculated as the optimum minus the policy score. |
| Q-table hash | Recomputed | Calculated from the current Q-table bytes. |

Saving only the original seed and training duration would
require repeating all previous training days whenever the
program restarts.

Although deterministic replay is possible in this synthetic
environment, its computational cost would increase with
the accumulated experience. It would also depend on the
original environment and random number generation remaining
unchanged.

In a real environment, historical observations might not
be reproducible at all.

The implemented checkpoint stores the complete learning
state instead. Resuming therefore requires processing only
the additional training days.

The experiment with 137 initial days and 863 additional
days produced a Q-table that was bitwise identical to
uninterrupted training for 1000 days.

## 2. Tools and storage

| Component | Selected tool | Alternative | Reason |
|---|---|---|---|
| Checkpoint format | JSON with SHA-256 checksum | Pickle | JSON is readable, portable and does not execute arbitrary Python objects during loading. The checksum helps detect accidental corruption. |
| Command-line library | argparse | Click | argparse is included in Python and supports subcommands, argument validation and help messages without another dependency. |
| Test tool | pytest | unittest | pytest provides concise assertions, parameterized tests and temporary directories. |
| Dependency pinning | requirements.txt with exact versions | uv.lock | A pinned requirements file is simple to install using pip in a fresh virtual environment. |
| Continuous integration | GitHub Actions | Local testing only | GitHub Actions runs tests automatically on repository changes and provides visible evidence of successful builds. |
| Numerical computations | NumPy | Python lists | NumPy provides efficient matrix operations, action masking and consistent array representations. |

The program separates learning algorithms, training state,
checkpoint storage and command-line interaction into
different modules.

This makes individual components easier to understand,
test and maintain.

The supplied lab08_core.py remains unchanged.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint | Reports that the file was not found and exits with a non-zero code. | test_missing_checkpoint |
| Truncated JSON checkpoint | Reports an invalid checkpoint without a traceback. | test_damaged_checkpoint |
| Invalid checksum | Rejects the checkpoint before restoring its contents. | Implemented in load_checkpoint; no dedicated checksum test yet. |
| Unsupported checkpoint version | Rejects the file and reports an unsupported version. | Implemented in load_checkpoint; no dedicated version test yet. |
| Invalid training duration | Rejects the argument and does not create an output file. | test_invalid_arguments |
| Negative delivery fee | Rejects the argument. | test_invalid_arguments |
| Negative seed | Rejects the argument. | test_invalid_arguments |
| Invalid alpha | Rejects the learning rate. | test_invalid_arguments |
| Invalid epsilon | Rejects the exploration probability. | test_invalid_arguments |
| Invalid half-life | Rejects the learning rate decay parameter. | test_invalid_arguments |
| Incompatible resume settings | Reports the mismatched parameter and does not create an output file. | test_resume_mismatch |

One failure that the current implementation does not fully
handle is an unexpected power loss while overwriting an
existing checkpoint.

The checksum can detect the damaged file afterwards, but
it cannot recover the previous checkpoint.

A possible improvement would be to write the new checkpoint
to a temporary file and replace the original file atomically
only after the write has completed successfully.

### Testing evidence

The local test suite completed with 24 passed tests.

The tests cover the supplied algorithm checks, checkpoint
restoration, separate-process training, reference policy
comparison, invalid arguments and strategy comparison.

The GitHub Actions workflow also completed successfully.

These results provide evidence that the tested requirements
are satisfied, although they do not prove correctness for
every possible input.

## 4. AI-use declaration

I used ChatGPT as a coding and learning assistant during
this assignment.

It helped me understand the assignment requirements,
organize the project structure, transfer the algorithms
from Lab 07 and develop the persistent training mechanism.

ChatGPT provided code drafts for learners.py, training.py,
checkpoint.py, __main__.py, the automated test suite and
the GitHub Actions workflow. It also assisted with the
requirements file and drafting the project documentation.

I performed the installation and configuration of Python
and Git, created the repository, prepared the virtual
environment, integrated the code into the project, executed
the commands and tests, resolved errors during setup and
verified the results on my computer.

I also created the incremental commits, pushed the changes
to GitHub and checked the continuous integration results.

The reported experimental results were obtained from
actual executions of the program rather than generated
or estimated by AI.
