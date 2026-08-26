# PROJECT: Unified Free-Energy Framework for Stochastic Control and Learning

You are building a research-grade codebase from an empty folder. Follow this spec exactly. Do not add features, files, or abstractions not listed below. Do not skip verification steps. If a formula, a result, or a comparison does not check out numerically, report the actual numbers and discrepancy — do not silently adjust code until output "looks right," and do not claim success without showing the verification output.

## Ground rules

1. **No hallucinated APIs.** Use only well-established libraries: numpy, scipy, cvxpy, matplotlib, pytest. If unsure whether a function/argument exists, check the library's actual signature before using it — do not guess.
2. **No unstated assumptions.** If a parameter, dimension, or design choice isn't specified below, stop and ask, or pick the simplest reasonable default and state it explicitly in a code comment — never silently invent behavior.
3. **Every numerical claim must be verified in code, not asserted in comments.** Each part below has an explicit verification step. That step must produce printed numbers (errors, p-values, correlation coefficients) — not just a plot.
4. **Write tests before declaring a module done.** Each module gets a corresponding tests/test_*.py with at least one sanity-check test (e.g. known closed-form case, conservation law, or boundary condition) — not just "does it run without crashing."
5. **Report honestly.** Part D is exploratory. If results are weak, inconclusive, or partial, say so directly in writeup.md — do not overstate confidence or force a narrative.
6. **Build incrementally, in the exact order below.** Do not start Part B until Part A's verification step passes and is confirmed. Do not start Part C until Part B's proof and verification are complete. Report status after each part before proceeding.

## Part A — Stochastic optimal control via two independent methods

**System:** linear system with additive noise: dx = (A x + B u) dt + σ dW, 2D state, 1D control. Use A = [[0,1],[0,-0.1]], B = [[0],[1]], σ = 0.3. Quadratic running cost q(x) = xᵀ Q x with Q = I, control cost (1/2) uᵀ R u with R = 1, terminal cost φ(x) = xᵀ Q_f x with Q_f = 10·I. Time horizon T = 2.0, dt = 0.02.

**Build:**
- dynamics/linear_system.py: implements the SDE via Euler-Maruyama integration. Test: with σ=0, verify it matches the deterministic linear ODE solution (scipy.integrate.odeint) within 1e-3.
- control/mpc_solver.py: finite-horizon LQR/MPC via cvxpy, receding horizon of 20 steps, re-solved at each timestep. This is the standard discrete-time LQR-MPC formulation — implement the discrete Riccati recursion or direct QP, your choice, but it must be a real constrained optimization call, not a hand-tuned gain.
- control/path_integral_mc.py: implements the Feynman-Kac free-energy value function via Monte Carlo — for a given state and time, roll out N=2000 samples of the *uncontrolled* (u=0) dynamics forward, compute V = −λ log( (1/N) Σ exp(−(1/λ)·[cost of rollout]) ) with λ = σ² (from the linearly-solvable condition σσᵀ = λR⁻¹, so λ = σ²/R = σ²). Extract the implied optimal control from the value function gradient via finite differences.

**Verification (must run and print output, not just claim it):**
- Run both solvers on the same initial state x0 = [1.0, 0.0].
- Compute the value function V(x0, 0) from both methods.
- Print: MPC value, path-integral MC value, absolute and relative difference.
- **Pass condition:** relative difference < 15% (Monte Carlo has real sampling noise — do not force tighter agreement than the method allows; report the actual number).
- Plot both methods' resulting state trajectories on the same axes, save to results/plots/part_a_trajectory_comparison.png.

## Part B — Maximum-entropy RL as free-energy minimization

**Task:** discretized inverted pendulum. Use Gymnasium's Pendulum-v1, wrap it with a discrete action set of 7 evenly spaced torque values in [-2, 2].

**Build:**
- learning/soft_q_learning.py: tabular or small-MLP soft Q-learning (your choice based on state discretization — if tabular, discretize angle into 24 bins and angular velocity into 24 bins). Update rule:
  Q(s,a) ← Q(s,a) + β[ r(s,a) + γ·α·log Σ_a' exp(Q(s',a')/α) − Q(s,a) ]
  Use α = 0.5, γ = 0.98, β = 0.1 decayed over training, train for at minimum 2000 episodes or until reward plateaus (define plateau as < 2% improvement over 100-episode rolling window).

**Required proof (write in proofs/contraction_proof.md, not just in code comments):**
Prove the soft Bellman operator (TQ)(s,a) = r(s,a) + γα log Σ_a' exp(Q(s',a')/α) is a contraction in sup-norm with modulus γ. Structure: (1) show the log-sum-exp function is 1-Lipschitz w.r.t. sup-norm in its input vector, (2) apply this to bound |TQ1(s,a) − TQ2(s,a)|, (3) conclude ‖TQ1−TQ2‖∞ ≤ γ‖Q1−Q2‖∞, (4) invoke Banach fixed-point theorem for convergence to a unique fixed point. This must be mathematically correct — verify each step, do not hand-wave the Lipschitz bound.

**Build:**
- learning/boltzmann_verification.py: after training, pick 10 representative states (visited frequently during training). At each: (1) compute theoretical π*(a|s) from trained Q-values via the exact softmax formula, (2) run 500 rollouts from that state under the trained (stochastic) policy, build empirical action-frequency histogram, (3) compute KL divergence (theoretical || empirical) and a chi-squared goodness-of-fit test, print both per state and averaged.
- **Pass condition:** report actual numbers. Do not declare success arbitrarily — state what KL divergence and p-value values you got and let the write-up interpret them honestly (a KL divergence near zero and non-significant chi-squared, i.e. failure to reject the null, is the expected "good" outcome).

## Part C — Surprise-based anomaly detection

**Build:**
- detection/surprise_detector.py: simulate two classes of sensor readings — "normal" (Gaussian, mean 0, std 1) and "anomalous" (Gaussian, mean 3, std 1.5), 1000 samples each, 80/20 train/test split.
- Fit a Gaussian model to normal training data only (scipy.stats.norm.fit).
- Compute Surprise(o) = −log p(o | fitted normal model) for all test data.
- Calibrate a threshold using the 95th percentile of surprise on held-out *normal* training data (proper calibration, not an arbitrary number).
- Report precision, recall, F1 on the test set. Print a confusion matrix.

## Part D — Unification comparison (exploratory — report honestly)

**Build:**
- unification/free_energy_comparison.py: for a shared set of 20 test states from the Part A system, compute: (1) Part A's control free-energy value V_control(x), (2) an analogous RL free-energy value by treating the same states as inputs to a soft-value function fit via the Part B methodology on this system (train a small soft-Q model on the Part A dynamics with a matching reward = −cost), (3) surprise score by fitting a Gaussian model to the visited-state distribution and scoring each test state's "unusualness."
- Compute Pearson correlation between all three pairs of quantities across the 20 states. Print the correlation matrix.
- Plot all three quantities (normalized to [0,1]) against each other, save to results/plots/part_d_unification.png.
- **In writeup.md, report the actual correlation numbers with no spin.** If correlations are weak (<0.3) or inconsistent, state that plainly and explain it may reflect that these are three different models fit independently rather than a single shared generative model — and note that a fully shared generative model is the natural next step, not something claimed as achieved here.

## Final deliverables checklist (verify each exists and works before finishing)

- [ ] dynamics/linear_system.py + passing test
- [ ] control/mpc_solver.py + control/path_integral_mc.py, Part A verification printed and plotted
- [ ] learning/soft_q_learning.py, trained, reward curve plotted
- [ ] proofs/contraction_proof.md, mathematically checked, no gaps
- [ ] learning/boltzmann_verification.py, KL/chi-squared results printed for all 10 states
- [ ] detection/surprise_detector.py, precision/recall/F1 printed
- [ ] unification/free_energy_comparison.py, correlation matrix printed and plotted
- [ ] writeup.md: states every formula used, reports every verification result with actual numbers, explicitly separates confirmed results from exploratory/partial ones
- [ ] README.md: how to reproduce every result with one command per part
- [ ] All tests/ pass via pytest

**Before declaring the project complete, run every verification script end to end from a clean environment and paste the actual console output into writeup.md's appendix. Do not summarize results you have not actually generated by running the code.**
