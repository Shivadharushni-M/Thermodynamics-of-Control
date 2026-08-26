# Unified Free-Energy Framework for Stochastic Control and Learning

A research codebase demonstrating that stochastic optimal control, maximum-entropy reinforcement learning, and surprise-based anomaly detection are connected through a shared mathematical quantity: free energy, computed via the log-sum-exp / log-partition-function form. Part A solves a linear-quadratic control problem two independent ways (MPC and path-integral Monte Carlo) and verifies they agree; Part B trains a soft Q-learning agent and proves + empirically verifies its optimal policy is a Boltzmann distribution; Part C builds a surprisal-based anomaly detector; Part D (exploratory) compares all three free-energy quantities on shared test states.

Full formulas, results, and honest discussion of what worked/didn't are in [`writeup.md`](writeup.md); the full soft-Bellman contraction proof is in [`proofs/contraction_proof.md`](proofs/contraction_proof.md); the original build specification is in [`SPEC.md`](SPEC.md).

## Setup

Requires Python 3.10+.

```bash
pip install numpy scipy cvxpy matplotlib pytest gymnasium scikit-learn
```

Run the full test suite (24 tests):

```bash
pytest
```

## Reproducing each part

### Part A — Stochastic optimal control

```bash
python verify_part_a.py
```

Prints the MPC vs. path-integral value comparison and saves `results/plots/part_a_trajectory_comparison.png`.

### Part B — Maximum-entropy RL

Train the soft Q-learning agent (2000 episodes, ~7 minutes) and save the Q-table, training history, and reward-curve plot:

```bash
python train_part_b.py
```

Then run the Boltzmann verification (KL divergence + chi-squared goodness-of-fit on the trained Q-table saved above):

```bash
python -m learning.boltzmann_verification
```

The contraction proof is a static document, not a script: [`proofs/contraction_proof.md`](proofs/contraction_proof.md).

### Part C — Surprise-based anomaly detection

```bash
python -m detection.surprise_detector
```

Prints the fitted Gaussian parameters, surprise score statistics, calibrated threshold, and precision/recall/F1/confusion matrix.

### Part D — Unification comparison (exploratory)

Requires Part B's trained artifacts to exist first only insofar as it trains its own small soft-Q analog internally (no dependency on `results/q_table.npy`); Part A's dynamics module is reused directly:

```bash
python -m unification.free_energy_comparison
```

Prints the 3-way Pearson correlation matrix and saves `results/plots/part_d_unification.png`.

## Project structure

```
dynamics/        Part A: linear SDE (Euler-Maruyama)
control/         Part A: MPC solver + path-integral MC value estimator
learning/        Part B: discretized Pendulum env, soft Q-learning, Boltzmann verification
detection/       Part C: surprisal-based anomaly detector
unification/     Part D: cross-part free-energy comparison
proofs/          Part B: soft Bellman contraction proof
tests/           pytest suite (24 tests across all four parts)
results/         saved plots, Q-table, and training history
```
