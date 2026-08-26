# Contraction Proof for the Soft Bellman Operator

This is a first-pass draft, time-boxed per session policy. Uncertain steps are flagged inline with `<!-- CHECK: reason -->` rather than being silently perfected. Not self-reviewed in a loop — posted as-is for external check.

## 1. The soft Bellman operator

For a Q-function `Q: S x A -> R`, define the soft (entropy-regularized) Bellman operator `T`:

```
(TQ)(s,a) = r(s,a) + gamma * alpha * log( Sum_{a'} exp( Q(s',a') / alpha ) )
```

where `s'` is the (assumed deterministic, or in expectation over the transition — see note below) next state, `gamma in (0,1)` is the discount factor, and `alpha > 0` is the fixed entropy temperature. Write `LSE_alpha(x) := alpha * log( Sum_i exp(x_i / alpha) )` for a vector `x`, so that `(TQ)(s,a) = r(s,a) + gamma * LSE_alpha(Q(s',.))`.

<!-- CHECK: for a stochastic environment, the operator should really be (TQ)(s,a) = E_{s' ~ P(.|s,a)}[ r(s,a) + gamma * LSE_alpha(Q(s',.)) ], with an expectation over s'. The Lipschitz/contraction argument below goes through unchanged because expectation is a convex combination (an average) of terms each individually bounded the same way, and averaging preserves a sup-norm bound — but I have not written out that extra averaging step explicitly, only the deterministic-transition version. -->

## 2. `LSE_alpha` is 1-Lipschitz with respect to the sup-norm

Claim: for any two vectors `x, y` in `R^n`,

```
| LSE_alpha(x) - LSE_alpha(y) | <= ||x - y||_inf
```

**Proof via the gradient / mean value theorem route** (the route suggested in the spec):

`LSE_alpha(x) = alpha * log( Sum_i exp(x_i/alpha) )`. Differentiating with respect to `x_j`:

```
d/dx_j LSE_alpha(x) = alpha * ( (1/alpha) * exp(x_j/alpha) ) / Sum_i exp(x_i/alpha)
                     = exp(x_j/alpha) / Sum_i exp(x_i/alpha)
                     = softmax(x/alpha)_j
```

This is exactly the softmax of `x/alpha` in coordinate `j`. Since softmax outputs are a probability distribution, `softmax(x/alpha)_j >= 0` for all `j` and `Sum_j softmax(x/alpha)_j = 1`.

So the gradient vector `grad LSE_alpha(x) = softmax(x/alpha)` has all non-negative entries summing to 1, i.e. it lies in the probability simplex. In particular, `||grad LSE_alpha(x)||_1 = 1` for every `x` (since entries are non-negative, the 1-norm is just the sum, which is 1).

By the mean value theorem applied along the line segment from `y` to `x` (LSE_alpha is smooth/differentiable everywhere, so MVT applies <!-- CHECK: citing MVT for a multivariate scalar-valued function here — the precise multivariate statement is: LSE_alpha(x) - LSE_alpha(y) = grad LSE_alpha(z)^T (x-y) for some z on the segment [x,y]; this is the standard mean value theorem for scalar-valued functions of several variables, which I'm citing as a standard result rather than re-deriving. -->):

```
LSE_alpha(x) - LSE_alpha(y) = grad LSE_alpha(z)^T (x - y)   for some z on the segment [x, y]
```

Taking absolute values and applying Holder's inequality (`|v^T w| <= ||v||_1 * ||w||_inf`):

```
| LSE_alpha(x) - LSE_alpha(y) | = | grad LSE_alpha(z)^T (x - y) |
                                <= ||grad LSE_alpha(z)||_1 * ||x - y||_inf
                                = 1 * ||x - y||_inf
                                = ||x - y||_inf
```

using `||grad LSE_alpha(z)||_1 = 1` shown above (true for every `z`, not just a specific one, since it's a softmax output regardless of `z`). This proves the claim: `LSE_alpha` is 1-Lipschitz in the sup-norm. QED (step 2).

<!-- CHECK: this is the standard, correct proof for this kind of bound and I'm confident in the mechanics (softmax gradient, simplex membership, Holder's inequality with p=1,q=inf). The one thing I'd flag as "cite rather than derive" is Holder's inequality itself and the multivariate MVT — both standard results, used here as black boxes. -->

## 3. Bounding `|(TQ1)(s,a) - (TQ2)(s,a)|`

For any two Q-functions `Q1, Q2` and any fixed `(s,a)` with corresponding next state `s'`:

```
(TQ1)(s,a) - (TQ2)(s,a) = [ r(s,a) + gamma * LSE_alpha(Q1(s',.)) ] - [ r(s,a) + gamma * LSE_alpha(Q2(s',.)) ]
                         = gamma * [ LSE_alpha(Q1(s',.)) - LSE_alpha(Q2(s',.)) ]
```

The reward term `r(s,a)` cancels exactly since both operators use the same reward function. Taking absolute values and applying the Lipschitz bound from step 2 (with `x = Q1(s',.)`, `y = Q2(s',.)`, both vectors indexed by action `a'`):

```
| (TQ1)(s,a) - (TQ2)(s,a) | = gamma * | LSE_alpha(Q1(s',.)) - LSE_alpha(Q2(s',.)) |
                             <= gamma * || Q1(s',.) - Q2(s',.) ||_inf
```

Now, `|| Q1(s',.) - Q2(s',.) ||_inf = max_{a'} |Q1(s',a') - Q2(s',a')|` is the max over actions at the *fixed* state `s'`, which is trivially `<= max_{(s'',a')} |Q1(s'',a') - Q2(s'',a')| = ||Q1 - Q2||_inf` (the sup-norm over the *entire* Q-function, all states and actions). So:

```
| (TQ1)(s,a) - (TQ2)(s,a) | <= gamma * ||Q1 - Q2||_inf
```

This holds for the arbitrary, fixed `(s,a)` we picked. QED (step 3).

## 4. `T` is a contraction with modulus `gamma`

Since the bound in step 3 holds for *every* `(s,a)` pair, and the right-hand side `gamma * ||Q1 - Q2||_inf` does not depend on `(s,a)`, we can take the max over all `(s,a)` on the left-hand side too:

```
||TQ1 - TQ2||_inf = max_{(s,a)} |(TQ1)(s,a) - (TQ2)(s,a)| <= gamma * ||Q1 - Q2||_inf
```

Since `gamma in (0,1)` (given as 0.98 in this project, which does satisfy `gamma < 1`), `T` is a contraction mapping on the space of bounded Q-functions equipped with the sup-norm, with contraction modulus `gamma`. QED (step 4).

<!-- CHECK: the space of bounded Q-functions on S x A with the sup-norm is a Banach space (complete normed vector space) — this needs S and A finite or the functions bounded, which holds here since S x A is finite (576 x 7 = 4032, a finite tabular setting) so every Q-function is trivially bounded and the space is finite-dimensional, hence automatically complete. I'm asserting completeness here rather than proving it in detail, since for a finite-dimensional normed space completeness is a standard fact (all norms on R^n are equivalent and R^n is complete) — citing rather than re-deriving. -->

## 5. Banach fixed-point theorem: existence, uniqueness, and convergence

The space `(R^{S x A}, ||.||_inf)` is a Banach space (complete, as noted in step 4's check for the finite tabular case here). Step 4 established that `T` is a contraction on this space with modulus `gamma < 1`.

By the **Banach fixed-point theorem** (contraction mapping theorem) — a standard result being invoked here, not re-derived: any contraction mapping `T` on a complete metric space has a **unique fixed point** `Q*`, satisfying `TQ* = Q*`, and for *any* starting point `Q0`, the sequence of iterates `Q_{k+1} = T Q_k` converges to `Q*` in the sup-norm, i.e. `||Q_k - Q*||_inf -> 0` as `k -> infinity`. Moreover the convergence rate is geometric: `||Q_k - Q*||_inf <= gamma^k * ||Q_0 - Q*||_inf`.

**Connection to the soft Q-learning update rule used in this project:** the tabular update

```
Q(s,a) <- Q(s,a) + beta * [ r(s,a) + gamma*alpha*log Sum_a' exp(Q(s',a')/alpha) - Q(s,a) ]
```

is a stochastic-approximation version of the exact operator update `Q <- TQ` — it moves `Q(s,a)` a fraction `beta` of the way toward the target `(TQ)(s,a)` computed from a single sampled transition, rather than applying the full expectation exactly. This is the standard Robbins-Monro-style stochastic approximation to fixed-point iteration.

<!-- CHECK: this is the point I'd flag as least rigorously closed in this draft. The Banach fixed-point theorem as stated guarantees convergence of the EXACT iteration Q_{k+1} = T Q_k. The actual tabular algorithm used in learning/soft_q_learning.py only updates ONE (s,a) entry per environment step (not a full synchronous sweep over all states), uses a SAMPLED next-state transition rather than the exact expectation (relevant if the environment were stochastic; Pendulum-v1's dynamics are in fact deterministic given the action, so this particular gap doesn't bite here in practice), and uses a fixed/decaying learning rate beta rather than beta=1 (full replacement). Proving that this asynchronous, sampled, partial-step stochastic-approximation version ALSO converges to the same Q* requires additional standard-but-separate machinery (e.g. stochastic approximation theory / Robbins-Monro conditions on the beta schedule, such as Sum(beta_k) = infinity and Sum(beta_k^2) < infinity, plus a "every state-action pair visited infinitely often" condition) that I have NOT proven here. I'm stating the connection qualitatively and citing that such extensions are standard in the RL convergence literature (e.g. Watkins & Dayan-style Q-learning convergence proofs adapted to the soft/entropy-regularized case), but I have not verified the specific Robbins-Monro conditions against this project's actual beta schedule (linear decay 0.1 -> 0.01, NOT satisfying Sum(beta_k) = infinity since it's bounded below by 0.01 and run for a finite fixed number of episodes — strictly speaking a decaying-to-a-positive-floor schedule like the one used here does not satisfy the classical Robbins-Monro square-summable-but-not-summable condition, since beta never goes to zero and the schedule is finite-horizon by construction). This is a real gap between "T is a contraction, so exact iteration converges" (proven above, steps 1-4) and "therefore this specific tabular algorithm with this specific finite beta schedule provably converges to Q*" (asserted qualitatively, not proven). -->

### Summary

- Steps 1-4 (operator definition, Lipschitz bound on log-sum-exp, operator-difference bound, contraction with modulus gamma) are proven directly and I'm confident in their correctness.
- Step 5's core citation (Banach fixed-point theorem implies unique Q* and convergence of exact iteration) is standard and correctly invoked.
- The gap flagged above — connecting the exact-iteration convergence guarantee to the specific sampled, asynchronous, finite-horizon-decaying-beta tabular algorithm actually implemented in `learning/soft_q_learning.py` — is real and not closed in this draft. The empirical Boltzmann verification (Part B, Step 4) provides supporting evidence that the trained Q-table's induced policy matches the theoretical Boltzmann distribution in practice, which is consistent with (though not a substitute for) a rigorous convergence proof for the specific algorithm variant used.
