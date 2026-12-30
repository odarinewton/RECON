# Identifiability and equivalence

## Why it matters

The inverse problem is not necessarily one-to-one. Let \(F(\theta)\) denote the function represented by parameters \(\theta\). If two distinct parameter settings satisfy \(F(\theta_1)=F(\theta_2)\) on the domain of interest, observations of that function cannot distinguish those settings without additional assumptions.

## Common neural-network symmetries

- **Hidden-unit permutation:** permuting units in a hidden layer and applying the corresponding permutation to adjacent weights leaves the network function unchanged.
- **Positive scaling for positively homogeneous activations:** for ReLU, scaling incoming weights/bias of a unit by a positive constant and inversely scaling its outgoing weights can preserve the function.
- **Overparameterisation:** multiple architectures and parameter counts can implement the same mapping.

The exact symmetries depend on the architecture, biases, activation functions, normalisation layers and constraints. RECON must not apply a generic symmetry claim without checking those conditions.

## Reporting levels

1. Behavioural match: error on a declared held-out distribution.
2. Functional equivalence on a finite test set: agreement only on that set.
3. Parameter recovery modulo symmetry: equivalence under a defined transformation group.
4. Exact parameter recovery: requires a canonical parameterisation and sufficient identifiability assumptions.
5. Architecture recovery: requires evidence that alternatives are distinguishable.

The default RECON report should state level 1 and should never silently upgrade it to levels 3–5.

## Local diagnostics

For a differentiable parameter-to-observation map \(J(\theta)=\partial F_{\mathcal D}(\theta)/\partial\theta\), rank deficiency indicates local directions in parameter space that do not change the observed outputs to first order. Full column rank is a local condition, not a universal proof of global identifiability. Numerical rank depends on scaling and tolerance; reports must include both.

For the affine relation \(\Delta V=W\Delta U\), only directions spanned by observed \(\Delta U\) constrain the corresponding action of \(W\). An offset cannot be recovered from differences alone.

## Relevant literature

See [the literature review](../research/literature_review.md) for primary work on local ReLU identifiability, activation symmetries and black-box parameter recovery. In particular, Expand-and-Cluster (Martinelli et al., 2024) is a directly relevant comparator that RECON must evaluate against before making novelty claims.

## Known results for ReLU networks
For architectures with non-increasing widths, Phuong and Lampert (ICLR 2020) show that permutation and positive rescaling of units are the only function-preserving transformations, within the class of networks their paper defines. Parameter-level recovery up to those symmetries is therefore well posed there. The architectures used in RECON's benchmarks widen (for example 4 to 5 units), so that theorem does not cover them, and RECON claims behaviour recovery only. Testing parameter-level agreement on non-increasing teachers is listed in the [cross-disciplinary leads](../research/CROSS_DISCIPLINARY_LEADS.md).
