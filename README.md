# Compute scheduling DQN benchmark

The scheduler chooses among three compute profiles over a 32-step workload.
Actions change the queue carried into the next step. The reward includes jobs
served, queued and dropped jobs, energy cost, profile changes, and the final
backlog.

## Reproduce the CPU pilot

Use Python with PyTorch, NumPy, and Matplotlib installed.

```powershell
python -m pip install torch numpy matplotlib
python scheduler_benchmark.py --train-scenarios 48 --episodes 100 --seeds 11 22 33 44 55 --out scheduler_pilot_run
```

The deterministic split contains 280 training, 60 validation, and 60 test
scenarios. The pilot samples episodes from the same 48 scenarios within the
training partition for all models and fits normalization on those scenarios.
The complete validation partition selects checkpoints, and the complete test
partition measures performance.

The rule-based scheduler selects the profile with the highest immediate
reward score under the current workload and energy price. The three DQN
variants use the same episode and update budgets. Evaluation reports episode
return, average queue length, dropped jobs, and energy use. Energy is measured
in simulator units per episode.

For a larger follow-up run, use a fresh output directory and raise the training
scenario count and episode budget:

```powershell
python scheduler_benchmark.py --train-scenarios 280 --episodes 240 --seeds 11 22 33 44 55 --out scheduler_full_run
```

Each run saves checkpoints, normalization and split data, a training CSV,
evaluation JSON, and plots in its output directory.
