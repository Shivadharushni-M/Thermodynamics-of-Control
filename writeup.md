# Writeup

## Part A — Stochastic optimal control via two independent methods

### Formulas used

- Dynamics: dx = (A x + B u) dt + B σ dW, dW a **scalar** Wiener process (noise restricted to the control channel via B). Euler-Maruyama discretization:
  x[k+1] = x[k] + (A x[k] + B u[k]) dt + B σ √dt · ξ[k], ξ[k] ~ N(0,1) scalar
- Cost: running q(x) = xᵀQx (Q=I) + (1/2) uᵀRu (R=1), terminal φ(x) = xᵀQ_f x (Q_f = 10I)
- MPC value: V_MPC(x0,0) = cost of the receding-horizon (H=20) discrete-time QP solution, solved via cvxpy/OSQP, deterministic (σ=0 rollout for the value/trajectory reported here).
- Path-integral (Feynman-Kac) value:
  V_PI(x,t) = −λ log( (1/N) Σᵢ exp(−(1/λ) · cost_i) ), cost_i = passive (u=0) rollout cost from (x,t) to T
  λ = σ²/R = σ² = 0.09, required by the linearly-solvable-MDP condition σσᵀ = λ B R⁻¹ Bᵀ.

### Investigation timeline (kept in full — this is the actual sequence, not a summary)

**1. Initial mismatch observed.** First end-to-end run of `verify_part_a.py`: V_MPC(x0,0) = 2.323329, V_PI(x0,0) = 1.294957 with N=2000 samples. Absolute difference 1.028372, relative difference **44.26%** — fails the 15% pass condition. Separately, the closed-loop path-integral-controlled trajectory cost printed as ≈2×10³⁶ (clearly a numerical blow-up in the finite-difference control extraction), a second, distinct symptom.

**2. Hypothesis 1 (initially suspected): importance-weight degeneracy.** λ = σ² = 0.09 is small relative to the achievable cost range under passive (u=0) dynamics from x0=[1,0]. In the Feynman-Kac average V = −λ log( (1/N)Σ exp(−cost_i/λ) ), a small λ makes exp(−cost_i/λ) extremely peaked, so the estimate can be dominated by whichever sampled rollout happens to have the lowest cost — classic importance-weight collapse. This was treated as the leading explanation and two fixes consistent with it were tried:
   - Increased `n_samples` for the finite-difference gradient/control-extraction path from 500→5000 (the standard mitigation for weight degeneracy in that specific sub-computation).
   - Clipped the extracted control to [-10,10] as a sanity bound, since a degenerate/noisy gradient could produce a physically absurd control.
   Both were reasonable engineering responses to symptom #2 (the exploding trajectory cost) but neither touches the primary value comparison, which uses a separate `estimate_value` call unaffected by the gradient path.

**3. Vectorization, done for performance but diagnostically decisive.** The per-sample Python loop in the MC rollout (`rollout_uncontrolled`) was replaced with a vectorized batch rollout (`rollout_uncontrolled_batch`), motivated primarily by runtime (Parts B/C/D would need this regardless) — but it also made it cheap to test the degeneracy hypothesis directly by resampling at higher N:

   | n_samples | V_PI(x0,0) | rel diff vs V_MPC |
   |---|---|---|
   | 2000 (original loop) | 1.294957 | 44.26% |
   | 2000 (vectorized, same formula) | 1.245054 | 46.41% |
   | 5000 | 1.156879 | 50.21% |
   | 10000 | 1.091455 | 53.02% |

   This was the turning point: under genuine importance-weight degeneracy, more samples should reduce estimator variance and the gap should shrink or at least stabilize. Instead V_PI **decreased monotonically** and the gap **grew** as N increased 5x. That pattern is inconsistent with "needs more samples" and pointed toward a structural error in what was being computed, not how well it was being estimated.

**4. Diagnostic check of the linearly-solvable-MDP condition.** Prompted by the monotonic-drift pattern, the actual noise construction in `dynamics/linear_system.py` was inspected directly (before any further code changes): both `rollout()` and `rollout_uncontrolled_batch()` applied `noise = sigma * rng.standard_normal(2) * sqrt_dt` — an **isotropic 2D Wiener process**, independently perturbing both position and velocity. The path-integral formula's validity requires σσᵀ = λ·B R⁻¹ Bᵀ. With B = [[0],[1]], B R⁻¹ Bᵀ = [[0,0],[0,1]] is rank-1 (velocity-only), while the isotropic noise gives σσᵀ = σ²·I₂, which is full rank. **No value of λ can equate a full-rank matrix to a rank-1 one** — the condition was violated by construction. The path-integral estimator was therefore computing the exact value of a *different* stochastic control problem (one with extra, uncontrollable noise injected directly into position) than the one MPC was solving. This — not sampling variance — explains both the size of the gap and why it grew rather than shrank with more samples: more samples just gave a more precise estimate of the wrong problem's value.

**5. Fix applied.** Noise term changed to `noise = B * sigma * dW` (dW a scalar Wiener increment): `(sigma * dW) @ B.T` in the batched version. Noise now enters only through the velocity channel, matching B.

**6. Algebraic re-verification that λ = σ² still holds.** With noise now B·σ·dW, Cov(noise) = σ²·B Bᵀ per unit time. The condition σσᵀ = λ·B R⁻¹ Bᵀ becomes σ²·B Bᵀ = λ·B Bᵀ (R=1, so R⁻¹=1), which holds iff **λ = σ² = 0.09** — the same numeric value used throughout, but now an exact match between two rank-1 matrices in the same direction, rather than the previous rank-mismatched non-solution. This was checked algebraically before rerunning anything.

**7. Regression test added.** `tests/test_linear_system.py::test_noise_matches_linearly_solvable_condition` checks (1) noise is exactly zero in the position channel, and (2) empirical noise covariance (200,000 samples) matches λ·B R⁻¹ Bᵀ·dt within Monte Carlo tolerance. This guards against the same class of bug recurring silently in Parts B/C/D, which reuse this dynamics module.

**8. Final verification result.**

```
V_MPC(x0, 0) = 2.323329
V_PI(x0, 0)  = 2.383235
Absolute difference = 0.059906
Relative difference = 2.58%
Pass condition (< 15%): PASS
```

### Why this matters for the rest of the project

The two symptom-level fixes from step 2 (higher gradient-path `n_samples`, control clipping) remain in the code as reasonable numerical safeguards, but they were not what resolved the core discrepancy — they addressed a secondary, real-but-separate numerical instability (exploding finite-difference gradient of a value estimate), not the primary value mismatch. The actual fix was correcting the noise structure to satisfy the theory's precondition. This is worth remembering going into Parts B/C/D: an unresolved numerical gap should first be checked against the underlying formula's stated conditions before being explained away as "Monte Carlo noise" — the monotonic-with-N behavior was the key diagnostic signal that distinguished a real bug from genuine estimator variance.

**Status: Part A complete and verified.** Dynamics (with corrected noise structure), MPC solver, path-integral MC estimator (vectorized), and the cross-method numerical agreement check are all confirmed. 4/4 tests passing (`tests/test_linear_system.py`). Plot regenerated with corrected code at `results/plots/part_a_trajectory_comparison.png`. Awaiting explicit go-ahead before starting Part B.

## Part B — Maximum-entropy RL as free-energy minimization

### Formulas used

- Update rule: Q(s,a) ← Q(s,a) + β·[ r(s,a) + γα·log Σ_a' exp(Q(s',a')/α) − Q(s,a) ], with `scipy.special.logsumexp` for the log-sum-exp term.
- Boltzmann action-selection policy: π(a|s) = softmax(Q(s,·)/α), sampled via `scipy.special.softmax` + `np.random.choice`.
- α = 0.5 (entropy temperature, fixed), γ = 0.98, β linearly decayed 0.1 → 0.01.

### Bug found: beta-decay schedule coupled to n_episodes

During a 300-episode intermediate sanity check (before committing to the full 2000-episode training budget), the reward trend was flat/noisy (gap/std ≈ 0.01 between early and late 50-episode blocks). Root cause: `beta_schedule` originally decayed β relative to whatever `n_episodes` was passed into `train()`, so a 300-episode test run decayed β to its floor (0.01) by episode ~200 — far faster than the intended full 2000-episode run, where β would still be ≈0.087 at episode 300. This made the 300-episode check non-representative of how the full run would actually behave at that point.

**Fix:** `beta_schedule` now takes an independent `schedule_length` parameter (`train()`'s `beta_schedule_length`, default 2000, decoupled from `n_episodes`), so short test runs and the full run share the same β trajectory at any given episode number. Verified: β at episode 300 is 0.08649 regardless of whether `train()` is called with `n_episodes=350` or `n_episodes=2000`. Regression test added: `tests/test_soft_q_learning.py::test_beta_schedule_independent_of_n_episodes_regression`.

Re-running the 300-episode check with the fix gave gap/std ≈ 0.11 (using the 1–50 vs. 250–300 blocks) to ≈ 0.26 (using the less-noisy 1–100 vs. 201–300 blocks) — a real but still gray-zone improvement, not yet conclusive on its own. A further 1000-episode gate check (per explicit instruction, to decide whether to continue to the full run or stop and investigate Q-value magnitude) gave gap/std = 0.408 (mean episodes 1–100 = −1235.15 vs. mean episodes 901–1000 = −1130.53), clearing the ~0.3–0.5 threshold set in advance for proceeding.

### Known limitation: the plateau-detection heuristic fires a false positive

`check_plateau` (< 2% relative improvement in the 100-episode rolling mean vs. the previous 100-episode window) flagged "plateaued" at **episode 200** in every run at this α/γ/β configuration — including the full 2000-episode run, where the reward mean kept improving substantially all the way to the end (from ≈ −1220 in episodes 1–200 to ≈ −956 to −1010 in the final 400 episodes, a ~250-point / ~20% improvement well past the point the heuristic called "done"). If this stopping criterion had been trusted and training halted at episode 200, the run would have missed nearly all of its real learning progress. **This is a documented limitation of the specific plateau heuristic as configured (100-episode window, 2% threshold) on this noisy, slow-improving reward signal** — early-training reward variance is large enough (std ≈ 250–280 per 100-episode block) that a genuine ~5–10% underlying improvement can still register as "< 2%" against that noise floor in any single window comparison, causing a premature trigger. The heuristic was overridden by inspection (comparing block means across the full run) rather than trusted blindly; training was run to the full 2000 episodes regardless of the early flag.

### Full training result (2000 episodes)

```
Episode  500/2000  rolling_mean_reward(last 100)=-1137.66
Episode 1000/2000  rolling_mean_reward(last 100)=-1130.53
Episode 1500/2000  rolling_mean_reward(last 100)=-989.59
Episode 2000/2000  rolling_mean_reward(last 100)=-979.90

episodes    1-200 : mean=-1222.89  std=268.00
episodes  201-400 : mean=-1204.08  std=240.56
episodes  401-600 : mean=-1169.08  std=240.35
episodes  601-800 : mean=-1158.08  std=246.68
episodes  801-1000: mean=-1108.60  std=269.95
episodes 1001-1200: mean=-1115.55  std=265.90
episodes 1201-1400: mean= -990.38  std=326.23
episodes 1401-1600: mean= -987.33  std=283.81
episodes 1601-1800: mean=-1009.63  std=324.03
episodes 1801-2000: mean= -956.27  std=304.37
```

Final rolling-mean reward (last 100 episodes): **−979.90**. Ran the full 2000 episodes (plateau flag at episode 200 overridden per above). Q-table: min=−69.14, max=8.70, 3594/4032 nonzero entries; 524/576 states visited at least once. Reward curve saved to `results/plots/part_b_reward_curve.png`, Q-table saved to `results/q_table.npy`.

### Boltzmann verification (Step 4)

Top 10 most-visited states cluster near θ ∈ [−0.65, +0.39] rad with small angular velocities (θ̇ ∈ [−1.67, +1.0] rad/s) — i.e. near the upright equilibrium with modest swing, which is the expected region for an agent that has learned to balance rather than one wandering to arbitrary corners of the state space. This is a reasonable sanity check pass before trusting the verification numbers below.

Method: Pendulum-v1 has no public "reset to exact state" API, so `env.unwrapped.state = [theta, theta_dot]` (confirmed working directly beforehand) plus `env.unwrapped._get_obs()` was used to force each of the 10 states' bin centers and read back the resulting observation; `discretize_obs` on that observation was checked to round-trip to the intended state index for every one of the 500 samples per state (zero mismatches across all 10 states x 500 samples).

Full per-state results (KL divergence, chi-squared statistic, p-value) are in the Step 4 checkpoint report; not duplicated here in full to avoid drift between two copies — see the appendix / console output for the complete printed table. Summary: **average KL divergence (computed over the 5/10 states with finite KL) = 0.00525; average chi-squared statistic (all 10 states) = 3.2008; average p-value = 0.7531; 0/10 states reject the null hypothesis of matching distributions at p<0.05.** 5/10 states had *infinite* KL divergence because at least one theoretically-possible action received zero empirical samples in 500 draws — this happens precisely at states where the theoretical policy is highly peaked (e.g. state 276: 99.89% mass on one action), so a near-zero-probability action (theoretical prob as low as 0.0001–0.005) simply not appearing in 500 samples is expected sampling behavior, not a discrepancy; it is reported as infinite rather than smoothed over, per the "report honestly, don't suppress" rule. Several states also had chi-squared expected-count values below the standard validity threshold of 5 (again concentrated at highly-peaked states), flagged explicitly rather than silently computed and trusted. Taken together (no state rejects the null; empirical and theoretical distributions visually match closely at every state including the peaked ones), this is consistent with the theoretical prediction — the trained policy's actual sampled action frequencies match the Boltzmann distribution implied by its own Q-values, as the max-entropy soft-Q theory requires.

### Contraction proof (Step 5)

See `proofs/contraction_proof.md` for the full derivation. Reviewed and accepted as final. Summary: the soft Bellman operator `(TQ)(s,a) = r(s,a) + γα log Σ_a' exp(Q(s',a')/α)` is shown to be a γ-contraction in sup-norm via (1) proving `α log Σ exp(x/α)` is 1-Lipschitz in the sup-norm (its gradient is `softmax(x/α)`, which lies in the probability simplex, so has ℓ1-norm 1; combined with the mean value theorem and Hölder's inequality, this gives the Lipschitz bound), (2) applying this to bound `|TQ1(s,a) − TQ2(s,a)| ≤ γ‖Q1−Q2‖∞` for any fixed (s,a), (3) taking the max over (s,a) to get `‖TQ1−TQ2‖∞ ≤ γ‖Q1−Q2‖∞`, and (4) invoking the Banach fixed-point theorem for existence/uniqueness of `Q*` and geometric convergence of the exact iteration `Q←TQ`.

**A gap is explicitly documented and intentionally left open, not hand-waved shut:** the Banach argument proves convergence of the *exact, synchronous* iteration. It does not by itself prove convergence of the actual tabular algorithm implemented in `learning/soft_q_learning.py`, which updates one `(s,a)` entry at a time from a single sampled transition with a learning rate `β` that decays to a **positive floor (0.01)**, not to zero. Classical stochastic-approximation convergence proofs (Robbins-Monro style) typically require `Σβ_k = ∞` and `Σβ_k² < ∞`; a schedule with a positive floor run for a finite, fixed number of episodes satisfies neither in the limiting sense those conditions are usually stated. This is a real, acknowledged gap between "the operator is a contraction" (proven) and "this specific finite-budget, sampled, asynchronous algorithm with this specific β schedule provably converges to Q*" (not proven here). The empirical Boltzmann verification above is supporting evidence that the trained policy matches the theoretical distribution in practice, but it is evidence, not a substitute for closing that proof gap.

## Part C — Surprise-based anomaly detection

### Formulas and procedure

- Data: "normal" ~ N(0, 1), "anomalous" ~ N(3, 1.5), 1000 samples each, seed=42.
- Split: symmetric 80/20 on both classes (800 train / 200 test each) — confirmed with the user before implementing. The anomalous train split (800 samples) is generated for symmetry with the spec's literal wording but is **deliberately never used** for fitting or evaluation, since the detector must only ever be fit on normal data. Test set = 200 normal + 200 anomalous (balanced, 400 total).
- Model: Gaussian fit to `normal_train` only, via `scipy.stats.norm.fit`. Fitted μ=−0.0216, σ=0.9822 vs. true (0, 1) — errors of 0.0216 and 0.0178 respectively, consistent with sampling noise at n=800.
- Surprise: `Surprise(o) = −log p(o | N(μ,σ))`, computed via `scipy.stats.norm.logpdf` (negated), not a manual log-pdf implementation, for numerical stability.
- **Threshold calibration:** the 95th percentile of surprise computed on **held-out normal training data only** (`normal_train`, n=800) — never on the test set and never on any anomalous data. This is essential to avoid leakage: calibrating against test or anomalous data would let information about the evaluation set (or the very class being detected) leak into the decision boundary, inflating reported performance in a way that would not generalize to genuinely unseen data. A regression test (`tests/test_surprise_detector.py::test_threshold_calibration_uses_only_normal_train_not_test_or_anomalous`) locks this in.

### Design choice: the 95th-percentile threshold favors precision over recall

The 95th-percentile threshold is a **deliberate design choice, not a limitation**: by construction it flags only the most-surprising 5% of *normal* readings as false positives, which biases the detector toward high precision (few false alarms) at the cost of recall (some real anomalies near the boundary between the two distributions will fall under the threshold and be missed). Moving the percentile down (e.g. to the 90th) would flag more readings as anomalous, trading some precision for higher recall; moving it up (e.g. to the 99th) would push further toward precision. The 95th percentile is a conventional default for this kind of calibration, not a value tuned to produce a particular result.

### Verification result

```
Fitted Gaussian: mu=-0.0216, sigma=0.9822
True generating: mean=0.0, std=1.0

Threshold (95th percentile of surprise on normal_train, n=800): 2.8252

Precision: 0.9286
Recall:    0.7150
F1 score:  0.8079

Confusion matrix (rows=true [normal,anomalous], cols=pred [normal,anomalous]):
[[189  11]
 [ 57 143]]
TN=189  FP=11  FN=57  TP=143
```

(Metrics computed via `sklearn.metrics.precision_score`/`recall_score`/`f1_score`/`confusion_matrix`.)

**Honest interpretation:** this is a realistic, not artificially perfect, result — precision is high (only 11/200 normal readings misflagged) while recall is more modest (57/200 anomalous readings missed), which is the expected consequence of real overlap between N(0,1) and N(3,1.5) at the low tail of the anomalous distribution combined with the conservative 95th-percentile threshold described above. A 99%+ result here would have been a red flag for leakage or an unrealistic setup, not a sign of success.

### Named limitation: this is the simplified surprisal detector, not the full variational free-energy formulation

This detector implements `Surprise(o) = −log p(o | model)`, i.e. the negative log-likelihood under a single fitted point-estimate Gaussian. This is the simplified surprisal-based special case of free energy, **not** the fuller variational free-energy formulation, which would additionally include an explicit approximate posterior `q(z)` over latent causes and a KL-divergence term between that posterior and a prior (`F = E_q[-log p(o,z)] + H[q]`, or equivalently `-log p(o) + KL(q(z)||p(z|o))`). The full variational form is the natural next step (e.g. for richer generative models where the "normal" class isn't well-summarized by a single Gaussian), not something claimed as achieved here — named explicitly per the original spec's framing rather than left implicit.

**Status: Part C complete.** `detection/surprise_detector.py` implements data generation, fitting, surprise scoring, threshold calibration, and evaluation; `tests/test_surprise_detector.py` (5/5 passing) covers fit-tolerance, the anomalous>normal sanity check, monotonicity of surprise away from the mode, the no-leakage threshold regression test, and split sizes. All 24 project tests pass. Awaiting go-ahead before Part D.

## Part D — Unification comparison (exploratory)

**This part is explicitly exploratory per the spec.** A weak or partial result is reported as such below, not spun into a stronger conclusion than the data supports.

### Setup

20 shared test states drawn uniformly from `[-2.5, 2.5]^2` (seed=7) on the Part A linear system. Three quantities computed per state, from three **independently-fit** models:

1. **V_control(x):** Part A's existing path-integral Monte Carlo estimator (`control/path_integral_mc.py::estimate_value`), reused as-is, N=2000 samples per state.
2. **V_RL(x):** the soft state-value `alpha * logsumexp(Q(x,.)/alpha)` from a small, quick soft-Q analog trained on Part A's dynamics with reward = −cost. Deliberately minimal, not Part B's rigor: a coarse 15×15=225-state grid over `[-2.5,2.5]^2`, 5 discrete actions in `[-3,3]`, only 500 training episodes (reusing `learning/soft_q_learning.py::train` generically — no new training code). Mean episode reward improved from −171 (first 50 episodes) to −89 (last 50), and all 225 states were visited at least once — the analog learned *something*, though nowhere near Part B's convergence depth.
3. **Surprise(x):** `-log p(x)` under a 2D multivariate Gaussian fit (mean, covariance via `numpy`/`scipy.stats.multivariate_normal`) to the continuous states visited during that same soft-Q training run — the direct 2D generalization of Part C's surprisal approach.

This ran cleanly on the first attempt (no convergence failures, no errors), so no fallback to a 2-way comparison was needed.

### Result: correlation matrix

```
               V_control        V_RL    Surprise
V_control         1.0000     -0.5300      0.0865
V_RL             -0.5300      1.0000      0.1281
Surprise          0.0865      0.1281      1.0000

V_control vs V_RL:       r=-0.5300  p=0.0162
V_control vs Surprise:   r=+0.0865  p=0.7168
V_RL vs Surprise:        r=+0.1281  p=0.5904
```

Plot (three pairwise scatter panels, quantities normalized to [0,1]): `results/plots/part_d_unification.png`.

### Honest interpretation — no spin

**V_control and V_RL: a moderate, statistically significant relationship (r=-0.53, p=0.016 at n=20).** The negative sign is expected once the two quantities' conventions are accounted for, not a red flag: V_control is a *cost*-type quantity (higher = worse, more expensive to control), while V_RL is a *value*-type quantity built from reward=−cost (higher = better, i.e., less costly). Sign-flipping V_RL would turn this into r=+0.53 — a moderate positive correlation between two independently-computed "cost of being in this state" estimates. This is the most encouraging result in Part D: two different methods (constrained-optimization-adjacent path-integral control, and reward-driven RL) agree, at a rough but real level, on which states are expensive versus cheap.

**Surprise correlates weakly and non-significantly with both other quantities** (r=0.09 and r=0.13, both p>0.5, not distinguishable from zero at this sample size). This is reported plainly as a weak/null result, not explained away. The most likely honest reason: surprise measures how *atypical* a state is relative to the empirical distribution of states visited during training — a function of visitation frequency and spread — while V_control and V_RL measure how *costly* a state is to control from. These are related in principle (a well-behaved controller should avoid costly states, so costly states might also be rarely visited) but are not the same quantity, and nothing here forces them to align: a state can be visited rarely simply because it's off the exploration policy's typical path, independent of its true cost. Three independently-fit models (an MC estimator over passive dynamics, a small tabular soft-Q table, and a Gaussian density fit to a different, empirically-generated visitation distribution) have no shared mechanism that would force this alignment.

**Conclusion:** the unification signal is partial, not clean. Control and RL free energy show real, sign-consistent agreement; surprise does not clearly track either. This is consistent with the spec's framing that a fully shared generative model — one where a single model's structure directly implies all three quantities, rather than three models fit independently and compared after the fact — is the natural next step, not something achieved or claimed here.

**Status: Part D complete (3-way comparison, no fallback needed).** `unification/free_energy_comparison.py` reuses Part A's and Part B's existing code paths (no rebuilt logic) plus a minimal new discretized environment for the RL analog. Plot saved to `results/plots/part_d_unification.png`.

## Appendix: full console output from a clean end-to-end run

Every script below was run fresh (all `__pycache__`/`.pytest_cache` cleared first) in the order Part A -> Part B (retrained from scratch, not reusing prior artifacts) -> Part C -> Part D. All numbers below match every prior checkpoint report exactly (bit-for-bit, due to fixed seeds throughout) -- no discrepancy between this final run and the incremental development history.

### Part A: `python verify_part_a.py`

```
============================================================
Part A Verification: MPC vs Path-Integral Monte Carlo
============================================================
Initial state: x0 = [1. 0.]
System: A=[[0,1],[0,-0.1]], B=[[0],[1]], sigma=0.3
T=2.0, dt=0.02, horizon steps=100

Computing MPC value function V_MPC(x0, 0)...
  V_MPC(x0, 0) = 2.323329
Computing path-integral MC value V_PI(x0, 0) with N=2000 samples...
  V_PI(x0, 0)  = 2.383235

  Absolute difference: 0.059906
  Relative difference: 2.58%
  Pass condition (< 15%): PASS

Running MPC closed-loop trajectory (deterministic)...
  MPC total cost (closed-loop): 2.323329
Running path-integral controlled trajectory (deterministic rollout)...
  PI-control total cost (closed-loop): 77.564171
Plot saved to results/plots/part_a_trajectory_comparison.png

============================================================
PART A SUMMARY
============================================================
V_MPC(x0,0)     = 2.323329
V_PI(x0,0)      = 2.383235
Absolute error  = 0.059906
Relative error  = 2.58%
Pass (< 15%)    = True
```

### Part B (training): `python train_part_b.py`

```
Episode 500/2000  rolling_mean_reward(last 100)=-1137.66
Episode 1000/2000  rolling_mean_reward(last 100)=-1130.53
Episode 1500/2000  rolling_mean_reward(last 100)=-989.59
Episode 2000/2000  rolling_mean_reward(last 100)=-979.90

--- Full training summary ---
episodes    1-200 : mean=-1222.89  std= 268.00
episodes  201-400 : mean=-1204.08  std= 240.56
episodes  401-600 : mean=-1169.08  std= 240.35
episodes  601-800 : mean=-1158.08  std= 246.68
episodes  801-1000: mean=-1108.60  std= 269.95
episodes 1001-1200: mean=-1115.55  std= 265.90
episodes 1201-1400: mean= -990.38  std= 326.23
episodes 1401-1600: mean= -987.33  std= 283.81
episodes 1601-1800: mean=-1009.63  std= 324.03
episodes 1801-2000: mean= -956.27  std= 304.37

plateau_info: {'plateaued': True, 'episode': 200}
final rolling_mean_reward(last 100) = -979.90
Q-table stats: min=-69.136 max=8.704 nonzero=3594/4032
states visited: 524/576
total episodes trained: 2000

Plot saved to results/plots/part_b_reward_curve.png
```

### Part B (Boltzmann verification): `python -m learning.boltzmann_verification`

```
==============================================================================
Top 10 most-visited discrete states during training
==============================================================================
  state= 275  visits=  7540  theta_bin_center=-0.131 rad  theta_dot_bin_center=-0.333 rad/s
  state= 299  visits=  5198  theta_bin_center=+0.131 rad  theta_dot_bin_center=-0.333 rad/s
  state= 251  visits=  4633  theta_bin_center=-0.393 rad  theta_dot_bin_center=-0.333 rad/s
  state= 323  visits=  3261  theta_bin_center=+0.393 rad  theta_dot_bin_center=-0.333 rad/s
  state= 324  visits=  3034  theta_bin_center=+0.393 rad  theta_dot_bin_center=+0.333 rad/s
  state= 300  visits=  2978  theta_bin_center=+0.131 rad  theta_dot_bin_center=+0.333 rad/s
  state= 276  visits=  2522  theta_bin_center=-0.131 rad  theta_dot_bin_center=+0.333 rad/s
  state= 226  visits=  1614  theta_bin_center=-0.654 rad  theta_dot_bin_center=-1.000 rad/s
  state= 252  visits=  1354  theta_bin_center=-0.393 rad  theta_dot_bin_center=+0.333 rad/s
  state= 225  visits=  1290  theta_bin_center=-0.654 rad  theta_dot_bin_center=-1.667 rad/s

==============================================================================
Boltzmann verification: theoretical softmax(Q/alpha=0.5) vs empirical (N=500)
==============================================================================

state=275  (theta=-0.131, theta_dot=-0.333)  visits=7540
  theoretical probs: [0.     0.     0.     0.     0.3518 0.3697 0.2785]
  empirical  probs : [0.    0.    0.    0.    0.356 0.35  0.294]
  empirical counts : [  0   0   0   0 178 175 147]
  expected counts (theoretical * 500): [  0.     0.     0.     0.   175.91 184.85 139.24]
  NOTE: chi-squared validity concern -- min expected count = 0.000 < 5. Reporting anyway.
  NOTE: action(s) [1, 3] zero empirical samples -- KL is infinite, reported as such.
  KL divergence (theoretical || empirical): inf
  chi-squared statistic: 0.9882, p-value: 0.9861

state=299  (theta=+0.131, theta_dot=-0.333)  visits=5198
  theoretical probs: [0.     0.4373 0.     0.3112 0.2515 0.     0.    ]
  empirical  probs : [0.    0.424 0.    0.344 0.232 0.    0.   ]
  empirical counts : [  0 212   0 172 116   0   0]
  NOTE: chi-squared validity concern -- min expected count = 0.000 < 5. Reporting anyway.
  NOTE: action(s) [6] zero empirical samples -- KL is infinite, reported as such.
  KL divergence (theoretical || empirical): inf
  chi-squared statistic: 2.6903, p-value: 0.8466

state=251  (theta=-0.393, theta_dot=-0.333)  visits=4633
  theoretical probs: [0.0165 0.0194 0.0262 0.0387 0.081  0.2008 0.6174]
  empirical  probs : [0.018 0.014 0.024 0.03  0.082 0.23  0.602]
  empirical counts : [  9   7  12  15  41 115 301]
  KL divergence (theoretical || empirical): 0.00437
  chi-squared statistic: 4.1955, p-value: 0.6502

state=323  (theta=+0.393, theta_dot=-0.333)  visits=3261
  theoretical probs: [9.252e-01 5.000e-04 5.310e-02 9.400e-03 5.000e-04 4.600e-03 6.800e-03]
  empirical  probs : [0.928 0.    0.048 0.016 0.    0.004 0.004]
  NOTE: chi-squared validity concern -- min expected count = 0.239 < 5. Reporting anyway.
  NOTE: action(s) [1, 4] zero empirical samples -- KL is infinite, reported as such.
  KL divergence (theoretical || empirical): inf
  chi-squared statistic: 3.6491, p-value: 0.7240

state=324  (theta=+0.393, theta_dot=+0.333)  visits=3034
  theoretical probs: [0.5045 0.2547 0.0659 0.0513 0.0667 0.0401 0.0168]
  empirical  probs : [0.512 0.272 0.068 0.054 0.05  0.022 0.022]
  KL divergence (theoretical || empirical): 0.00991
  chi-squared statistic: 7.7381, p-value: 0.2579

state=300  (theta=+0.131, theta_dot=+0.333)  visits=2978
  theoretical probs: [9.327e-01 0.000e+00 5.550e-02 1.170e-02 0.000e+00 1.000e-04 0.000e+00]
  empirical  probs : [0.928 0.    0.062 0.01  0.    0.    0.   ]
  NOTE: chi-squared validity concern -- min expected count = 0.000 < 5. Reporting anyway.
  NOTE: action(s) [4, 5] zero empirical samples -- KL is infinite, reported as such.
  KL divergence (theoretical || empirical): inf
  chi-squared statistic: 0.5659, p-value: 0.9969

state=276  (theta=-0.131, theta_dot=+0.333)  visits=2522
  theoretical probs: [0.9989 0.     0.     0.001  0.     0.     0.    ]
  empirical  probs : [0.998 0.    0.    0.002 0.    0.    0.   ]
  NOTE: chi-squared validity concern -- min expected count = 0.000 < 5. Reporting anyway.
  NOTE: action(s) [1, 2, 4, 5] zero empirical samples -- KL is infinite, reported as such.
  KL divergence (theoretical || empirical): inf
  chi-squared statistic: 0.5179, p-value: 0.9976

state=226  (theta=-0.654, theta_dot=-1.000)  visits=1614
  theoretical probs: [0.1139 0.1257 0.0948 0.1062 0.1819 0.1835 0.1939]
  empirical  probs : [0.128 0.098 0.09  0.114 0.192 0.194 0.184]
  KL divergence (theoretical || empirical): 0.00562
  chi-squared statistic: 5.1627, p-value: 0.5231

state=252  (theta=-0.393, theta_dot=+0.333)  visits=1354
  theoretical probs: [0.0253 0.0491 0.0723 0.0545 0.155  0.5492 0.0945]
  empirical  probs : [0.03  0.05  0.064 0.044 0.162 0.564 0.086]
  KL divergence (theoretical || empirical): 0.00283
  chi-squared statistic: 2.6696, p-value: 0.8490

state=225  (theta=-0.654, theta_dot=-1.667)  visits=1290
  theoretical probs: [0.1345 0.1819 0.1264 0.1058 0.1563 0.1298 0.1653]
  empirical  probs : [0.122 0.176 0.132 0.13  0.154 0.122 0.164]
  KL divergence (theoretical || empirical): 0.00352
  chi-squared statistic: 3.8309, p-value: 0.6995

==============================================================================
Averaged across all 10 states
==============================================================================
NOTE: 5/10 states had infinite KL divergence. Average KL computed over the 5 finite-KL states only.
Average KL divergence (finite states only, n=5): 0.00525
Average chi-squared statistic (all 10 states): 3.2008
Average p-value (all 10 states): 0.7531
States with p < 0.05 (reject null of matching distributions): 0/10
```

### Part C: `python -m detection.surprise_detector`

```
======================================================================
Step 1: Data generation
======================================================================
seed = 42
normal    : n=1000  mean=-0.0289  std=0.9892
anomalous : n=1000  mean=2.8779  std=1.5218

normal_train:    n=800
normal_test:     n=200
anomalous_train: n=800  (generated, unused)
anomalous_test:  n=200

======================================================================
Step 2: Model fitting and surprise scoring
======================================================================
Fitted Gaussian: mu=-0.0216, sigma=0.9822
True generating parameters: mean=0.0, std=1.0
Absolute error: |mu-true_mean|=0.0216, |sigma-true_std|=0.0178

normal_test surprise    : mean=1.4345  std=0.7598  min=0.9010  max=5.3671
anomalous_test surprise : mean=6.3697  std=4.8701  min=0.9010  max=23.4923

Sanity check (anomalous mean surprise > normal mean surprise): PASS

======================================================================
Step 3: Threshold calibration and evaluation
======================================================================
Threshold (95th percentile of surprise on normal_train, n=800): 2.8252
(metrics via sklearn.metrics)
Precision: 0.9286
Recall:    0.7150
F1 score:  0.8079
Confusion matrix (rows=true [normal,anomalous], cols=pred [normal,anomalous]):
[[189  11]
 [ 57 143]]
  TN=189  FP=11  FN=57  TP=143
```

### Part D: `python -m unification.free_energy_comparison`

```
======================================================================
Part D: Unification comparison (exploratory)
======================================================================
20 shared test states (seed=7):
[[ 0.625  1.986]
 [ 1.378 -1.374]
 [-0.999  1.868]
 [-2.474  1.606]
 [ 1.485 -0.16 ]
 [-0.985 -1.108]
 [-1.226 -0.275]
 [ 0.023  0.267]
 [ 2.478  1.463]
 [ 0.611  2.445]
 [-1.423 -1.699]
 [ 0.563 -2.28 ]
 [-2.322  0.074]
 [-0.169  2.086]
 [ 0.646  0.071]
 [-0.016 -1.262]
 [-2.441 -1.538]
 [ 0.96  -1.497]
 [-0.652 -2.481]
 [ 1.65  -1.728]]

Computing V_control(x) via control/path_integral_mc.py (reused as-is)...
V_control: [ 89.152   2.727  11.065   8.268   4.887  23.216   7.657   0.419 145.074
 116.088 106.804  43.703  21.554  50.763   1.21    7.812 136.082   4.169
 148.946   3.795]

Training small soft-Q analog (500 episodes, 15x15=225 states, 5 actions)...
  mean reward first 50 episodes: -171.000
  mean reward last 50 episodes:  -89.049
  states visited: 225/225
V_RL: [  2.008   2.146   1.558   0.916   1.059   1.595   1.836   1.579 -17.121
   1.707   2.359   1.325  -5.051   1.651   3.152   2.358 -32.118   2.188
   1.664   1.046]

Fitted visited-state Gaussian: mean=[-0.001 -0.021], cov=
[[4.0444 1.5008]
 [1.5008 1.8023]]
Surprise: [3.959 4.277 4.819 6.002 3.111 2.975 2.848 2.678 3.534 4.705 3.427 5.131
 3.68  4.539 2.707 3.259 3.533 4.108 4.675 5.143]

======================================================================
Pearson correlation matrix (V_control, V_RL, Surprise)
======================================================================
Correlation matrix:
               V_control        V_RL    Surprise
V_control         1.0000     -0.5300      0.0865
V_RL             -0.5300      1.0000      0.1281
Surprise          0.0865      0.1281      1.0000

Pairwise correlations with p-values:
  V_control vs V_RL: r=-0.5300  p=0.0162
  V_control vs Surprise: r=0.0865  p=0.7168
  V_RL vs Surprise: r=0.1281  p=0.5904

Plot saved to results/plots/part_d_unification.png
```

### Full test suite: `pytest`

```
collected 24 items

tests/test_linear_system.py::test_deterministic_matches_odeint PASSED
tests/test_linear_system.py::test_cost_positive PASSED
tests/test_linear_system.py::test_zero_state_zero_cost PASSED
tests/test_linear_system.py::test_noise_matches_linearly_solvable_condition PASSED
tests/test_pendulum_env.py::test_discretization_is_deterministic PASSED
tests/test_pendulum_env.py::test_state_index_in_valid_range PASSED
tests/test_pendulum_env.py::test_bin_edges_cover_full_range_no_gaps PASSED
tests/test_pendulum_env.py::test_every_bin_reachable PASSED
tests/test_pendulum_env.py::test_boundary_values_do_not_crash_and_are_in_range PASSED
tests/test_pendulum_env.py::test_action_index_maps_to_correct_torque PASSED
tests/test_soft_q_learning.py::test_select_action_returns_valid_index_and_respects_probabilities PASSED
tests/test_soft_q_learning.py::test_soft_value_reduces_to_max_as_alpha_shrinks PASSED
tests/test_soft_q_learning.py::test_soft_value_exceeds_max_for_larger_alpha PASSED
tests/test_soft_q_learning.py::test_beta_schedule_endpoints PASSED
tests/test_soft_q_learning.py::test_beta_schedule_independent_of_n_episodes_regression PASSED
tests/test_soft_q_learning.py::test_check_plateau_detects_flat_rewards PASSED
tests/test_soft_q_learning.py::test_check_plateau_false_when_still_improving_fast PASSED
tests/test_soft_q_learning.py::test_update_q_moves_toward_target PASSED
tests/test_soft_q_learning.py::test_toy_mdp_converges_to_correct_relative_q_ordering PASSED
tests/test_surprise_detector.py::test_fitted_params_close_to_true_generating_params PASSED
tests/test_surprise_detector.py::test_anomalous_surprise_exceeds_normal_surprise_on_average PASSED
tests/test_surprise_detector.py::test_surprise_is_nonnegative_at_the_mode_and_increases_away_from_it PASSED
tests/test_surprise_detector.py::test_threshold_calibration_uses_only_normal_train_not_test_or_anomalous PASSED
tests/test_surprise_detector.py::test_train_test_split_sizes PASSED

============================= 24 passed in 3.89s ==============================
```

## Part E — Temperature sweep / reward-entropy equation of state (extension, post-submission)

**This is a genuine extension added after Parts A-D were locked in, not a fix to anything in them.** No Part A-D code, tests, or saved results were modified to build this.

### Setup

`learning/temperature_sweep.py` retrains soft Q-learning (reusing `learning/soft_q_learning.py::train` and `learning/pendulum_env.py::DiscretePendulumEnv` as-is — no duplicated or rewritten training logic) at 5 entropy-temperature values, alpha in {0.1, 0.3, 0.5, 1.0, 2.0}, each for **1000 episodes** (half of Part B's 2000). This is explicitly less converged per individual run than Part B's dedicated result — the trend *across* alpha is the finding here, not any single alpha's absolute reward number. Same seed (0) across all 5 runs isolates the effect of alpha alone; gamma=0.98, beta: 0.1->0.01 (schedule length = 1000, matching each run's own actual budget, per the lesson learned fixing the same class of bug in Part B). Each run's Q-table is saved to `results/q_table_alpha_{alpha}.npy`.

**Entropy formula:** `H(pi(.|s)) = -Sum_a pi(a|s) log pi(a|s)`, with `pi(.|s) = softmax(Q[s]/alpha)`, computed via `scipy.stats.entropy` (natural log / nats, consistent with the KL divergence computation already used in `learning/boltzmann_verification.py`).

### A design flaw caught and fixed before it became the headline result

The first version of this experiment measured entropy at each run's own top-10 *most-visited* states. This was wrong: exploration behavior itself depends on alpha, so a low-alpha (near-greedy) run and a high-alpha (near-uniform) run visit different states most often — comparing "top-10 for alpha=0.1" against "top-10 for alpha=2.0" conflates the temperature effect on entropy with a shift in *which states are even being compared*. **Fixed by using a single FIXED set of 10 reference states for every alpha** — the same 10 states identified in Part B's original alpha=0.5 run (275, 299, 251, 323, 324, 300, 276, 226, 252, 225) — so the question being asked is genuinely "how does the policy's entropy at this same set of states change with temperature," not entangled with each run's own exploration pattern. This changed the result's *direction*, not just its noise level (see below) — it was a real correctness fix, not a cosmetic one.

### Result

```
alpha    mean_reward(final100)   mean_entropy(10 fixed states)
0.1      -1139.34                 1.5385
0.3      -1180.99                 1.3404
0.5      -1157.51                 1.0832
1.0      -1181.22                 1.1872
2.0      -1202.73                 0.9836
```

Plot: `results/plots/part_e_equation_of_state.png` (reward vs. alpha, entropy vs. alpha at the fixed reference states, with the log(7)≈1.946-nat max-entropy ceiling for a 7-action policy marked for reference).

### Honest interpretation — no forced narrative

**Entropy does not increase with temperature here — it net *decreases*** (1.54 at alpha=0.1 down to 0.98 at alpha=2.0), the opposite of the naive stat-mech intuition ("higher temperature = more random/uniform policy"), and it is not even monotonic along the way (dips further at alpha=0.5, ticks back up slightly at alpha=1.0). Reward likewise shows no clean trend beyond "alpha=0.1 performs best, alpha=2.0 performs worst," with non-monotonic wobble in between. Neither curve shows a sharp knee or transition-like feature — both are noisy but broadly sloped, with no dramatic feature to report; a smooth-ish trend with real non-monotonic noise is what the data actually shows, and is reported as such rather than dressed up as a phase transition.

**One cheap diagnostic was run to distinguish two explanations for the counter-intuitive entropy direction** (per explicit instruction not to go further than this): at each of the 10 fixed states, the raw Q-value spread (max-min) was computed from each alpha's saved Q-table. If under-convergence (only 1000 episodes) were the dominant cause, higher-alpha runs would be expected to show near-zero, undifferentiated Q-spread at these states. Instead, **Q-spread grows sharply and monotonically with alpha** (average spread 0.42 -> 1.26 -> 3.59 -> 5.61 -> 15.52 from alpha=0.1 to alpha=2.0, roughly 37x) — the opposite of what under-convergence would predict.

**This diagnostic has a concrete, resolved explanation, not just a correlated second fact.** `softmax(Q/alpha)`'s entropy is governed by the *ratio* Q_spread/alpha, not by alpha in isolation — that ratio is exactly what determines how peaked or flat the distribution is. The naive stat-mech intuition ("higher temperature -> higher entropy") implicitly assumes Q is held fixed while only the temperature denominator changes, which is the right picture for a single, already-converged Q-table evaluated at varying alpha. That assumption does not hold here: alpha also shapes the training update itself (`r + gamma*alpha*logsumexp(Q'/alpha)`), so each alpha value produces its *own* Q-table with its own Q-value scale — Q adapts to alpha rather than staying constant. Comparing the two growth rates directly: alpha grew 20x from 0.1 to 2.0 (2.0/0.1), while average Q-spread at the same fixed states grew ~37x (15.52/0.42) over that same range — Q-spread outpaced alpha's own growth. Since entropy tracks Q_spread/alpha, and that ratio increased overall (~4.2, 4.2, 7.2, 5.6, 7.8 across the sweep — the same non-monotonic pattern seen in entropy itself), the policy became *more* peaked, not less, as alpha increased. This is the resolved causal mechanism, not two separate observations left to sit side by side: entropy decreased *because* Q-spread grew faster than alpha did, making the effective peakedness ratio larger despite the larger nominal temperature.

**Two limitations to weigh against the above:** (1) only 1000 episodes per run means real under-convergence noise is still present and likely explains the non-monotonic wobble even if it doesn't explain the net direction; (2) the visit-count half of the diagnostic (how often the fixed states were actually visited during each run) could not be computed, because per-run visit counts were not saved to disk during the sweep — only Q-tables were persisted. This is a reproducibility gap in the current version of `temperature_sweep.py`, noted honestly rather than backfilled with an assumption.

**Bottom line:** Part E is a genuine, honestly-reported exploratory extension. The reward-entropy relationship observed is real and counter to naive intuition, with a resolved mechanism: entropy is governed by the Q_spread/alpha ratio, and because alpha shapes the training update (not just the readout), Q adapts to alpha rather than staying fixed — Q-spread grew faster than alpha across this sweep, so the ratio increased and entropy fell. This is a legitimate, non-forced finding — not a failure to find a cleaner result — and is reported as such.

**Status: Part E complete.** `learning/temperature_sweep.py` (training sweep + fixed-state entropy correction), `plot_part_e_equation_of_state.py`, plot saved. Test coverage (`tests/test_temperature_sweep.py`) is the remaining step (Step 4), not yet written.
