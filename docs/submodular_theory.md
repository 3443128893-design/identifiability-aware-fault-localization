# Formal properties of discriminability-aware multi-topology placement

## Definitions

Let \(U\) be the finite set of candidate sensor buses, \(\mathcal{T}_{\rm tr}\)
the set of training topologies, and \(V_t\) the demand buses under topology
\(t\). The locked validation and test topologies are excluded from all quantities
defined below.

For candidate \(s\in U\), let \(d_s\ge 0\) denote its training-only normalized
faulted-section discriminability score. In the implementation, \(d_s\) is a
min-max normalized Fisher ratio computed from the mean absolute three-phase
voltage change at bus \(s\). Let

\[
q_t(v,s)=\exp[-\operatorname{dist}_t(v,s)/\tau]\in[0,1]
\]

be the topology-dependent similarity between demand bus \(v\) and sensor bus
\(s\), where disconnected pairs have similarity zero. Define

\[
D(S)=\frac{1}{K_{\max}}\sum_{s\in S}d_s
\]

and

\[
C(S)=\frac{1}{\sum_{t\in\mathcal T_{\rm tr}}|V_t|}
\sum_{t\in\mathcal T_{\rm tr}}\sum_{v\in V_t}
\max_{s\in S}q_t(v,s),
\]

with \(\max_{s\in\varnothing}q_t(v,s)=0\). The proposed objective is

\[
F_\alpha(S)=\alpha D(S)+(1-\alpha)C(S),\qquad 0\le\alpha\le1.
\]

The constant \(K_{\max}=30\) is the largest reported budget. Using one constant
for all budgets makes the greedy ordering nested: a budget-\(K\) placement is
the first \(K\) elements of the same ranking.

## Proposition 1: normalization and nonnegativity

For every \(S\subseteq U\) with \(|S|\le K_{\max}\), \(D(S)\in[0,1]\),
\(C(S)\in[0,1]\), and \(F_\alpha(S)\in[0,1]\).

**Proof.** Min-max normalization gives \(0\le d_s\le1\). Therefore
\(0\le D(S)\le |S|/K_{\max}\le1\). Every similarity and hence every maximum
in \(C(S)\) lies in \([0,1]\), so their normalized average lies in the same
interval. A convex combination of the two terms also lies in \([0,1]\).
\(\square\)

## Proposition 2: monotonicity and submodularity

The set function \(F_\alpha:2^U\rightarrow\mathbb{R}_{\ge0}\) is normalized,
monotone, and submodular.

**Proof.** The discriminability term is a nonnegative modular function:

\[
D(A\cup\{x\})-D(A)=d_x/K_{\max}\ge0.
\]

It is therefore monotone and submodular. For fixed \((t,v)\), define
\(c_{t,v}(S)=\max_{s\in S}q_t(v,s)\). For \(A\subseteq B\subseteq U\) and
\(x\notin B\), its marginal gain is

\[
\Delta_x c_{t,v}(A)=
\max\{0,q_t(v,x)-c_{t,v}(A)\}.
\]

Because \(c_{t,v}(A)\le c_{t,v}(B)\),

\[
\Delta_x c_{t,v}(A)\ge\Delta_x c_{t,v}(B),
\]

which is the diminishing-returns condition. Thus every \(c_{t,v}\) is
monotone submodular. A nonnegative weighted sum of submodular functions is
submodular, so \(C\), and consequently \(F_\alpha\), are monotone submodular.
Both terms are zero on the empty set, hence the objective is normalized.
\(\square\)

## Corollary 1: greedy approximation guarantee

Let \(S_K^{\rm gr}\) be the size-\(K\) set returned by repeatedly adding the
candidate with maximum marginal gain in \(F_\alpha\), and let \(S_K^\star\) be
an optimal size-at-most-\(K\) set. Then

\[
F_\alpha(S_K^{\rm gr})\ge
\left(1-\frac{1}{e}\right)F_\alpha(S_K^\star).
\]

This is the standard cardinality-constrained result for normalized monotone
submodular maximization. The guarantee applies to the placement objective, not
directly to classifier accuracy or Macro-F1; empirical experiments are required
to establish the connection to the downstream faulted-section task.

## Computational complexity

With a precomputed similarity tensor, a direct greedy implementation costs

\[
O(K|U|\sum_{t\in\mathcal T_{\rm tr}}|V_t|)
\]

time and \(O(|U|\sum_t|V_t|)\) memory. Maintaining the current coverage vector
avoids recomputing \(C(S)\) from scratch. Lazy-greedy priority queues can reduce
the practical number of marginal-gain evaluations without changing the result,
because submodularity supplies valid upper bounds on stale gains.

All-pairs unweighted topology distances cost
\(O(|\mathcal T_{\rm tr}||U|(|V|+|E|))\) using one breadth-first search per
candidate. Weighted electrical distances can replace hop distance and retain
the proof, provided the resulting similarities are fixed, nonnegative singleton
scores before set selection.

## Assumptions and claim boundaries

1. Discriminability is estimated only from operational training faults. Using
   validation or test faults would invalidate the experimental protocol, even
   though it would not change the mathematical proof.
2. Candidate and demand sets are fixed before optimization. Missing sensors at
   run time are evaluated as perturbations and are not silently reoptimized.
3. The approximation guarantee concerns \(F_\alpha\). It does not guarantee
   optimal physical observability, classifier calibration, or fault-location
   accuracy.
4. Multi-topology averaging targets expected training-topology coverage. A
   worst-case robust objective based on a minimum over topologies is generally
   not submodular and would require a different optimization argument.
5. The snapshot OpenDSS experiments support steady-state voltage-signature
   claims. They do not establish EMT-accurate inverter transient behavior.

## Paper-ready proposition statement

> For nonnegative training-only bus discriminability scores and fixed
> topology-dependent similarities, the proposed discriminability-aware
> multi-topology placement objective is a normalized monotone submodular set
> function. Therefore, under a cardinality budget, greedy placement achieves a
> \((1-1/e)\)-approximation to the optimal objective value.
