# Mathematical specification (working draft 0.1)

## 1. Scope and notation

Let an unknown deterministic oracle be a function

\[
 f: \mathcal X \rightarrow \mathcal Y,
\]

where the input and output spaces are not assumed to be Euclidean until an explicit representation map is selected. The oracle may instead be stochastic, stateful, context-dependent, or partially observable. Those cases require an expanded observation model and are not silently treated as deterministic.

An observation is a tuple

\[
 o_i=(x_i,y_i,m_i), \qquad y_i=f(x_i),
\]

where \(m_i\) is provenance/metadata (oracle version, timestamp, decoding settings, context, seed, query identifier, and representation information). For stochastic oracles, the record must additionally distinguish a single draw from an estimate of a conditional distribution.

A finite dataset is \(\mathcal D=\{o_i\}_{i=1}^{n}\). Its sampling policy and support are part of the experiment definition. A finite set of observations does not define behaviour outside its sampled support without assumptions.

## 2. Representation maps

Relational arithmetic requires representations. Define explicit maps

\[
 \phi_X: \mathcal X \to \mathbb R^{d_x},\qquad
 \phi_Y: \mathcal Y \to \mathbb R^{d_y}.
\]

For each observation, let \(u_i=\phi_X(x_i)\) and \(v_i=\phi_Y(y_i)\). The representation specification must state:

- coordinate meaning and ordering;
- units, scaling, normalisation and centring;
- tokenisation/decoding or feature extraction procedure, if applicable;
- whether the coordinates are observed from the target, externally computed, or learned;
- model/version and provenance of any external embedding;
- information discarded by the map and whether it is injective on the domain of interest.

A vector derived from output text is a representation of the output text under \(\phi_Y\). It is not thereby an internal activation of the target network. That stronger interpretation requires direct, documented access to the target's internal state.

## 3. Relational observations

For an ordered pair \((i,j)\), define the input and output secants

\[
 \Delta u_{ij}=u_j-u_i,\qquad
 \Delta v_{ij}=v_j-v_i.
\]

The first RECON relation graph is a directed weighted graph

\[
 G=(V,E),\quad V=\{1,\ldots,n\},
\]

where an edge \(i\to j\) stores \((\Delta u_{ij},\Delta v_{ij})\) and the identities of its endpoint observations. An implementation may store one canonical orientation and derive the reverse edge by negation; this is a storage optimisation, not a change in mathematical meaning.

Required algebraic invariants include:

1. antisymmetry: \(\Delta u_{ji}=-\Delta u_{ij}\), \(\Delta v_{ji}=-\Delta v_{ij}\);
2. zero self-relation: \(\Delta u_{ii}=0\), \(\Delta v_{ii}=0\);
3. cycle consistency for exact differences: \(\Delta u_{ij}+\Delta u_{jk}=\Delta u_{ik}\), and likewise for \(v\).

These properties follow from subtraction and are not evidence of a neural mechanism. They are validation invariants for the representation and graph implementation.

The complete graph has \(n(n-1)\) directed edges (or \(n(n-1)/2\) canonical undirected pairs). It is expensive for large \(n\); sparse neighbourhoods, sampled pairs, or structured designs may be used, but the pair-selection policy must be recorded because it changes which relations are available.

## 4. What the relations establish

The pairwise graph is a lossless re-expression of the represented observations when all pairs are retained and node values are available. It does not create new empirical information by itself. Its possible value is computational or statistical: it may expose useful constraints, improve conditioning, enable robust aggregation, or support sample-efficient inference under a restricted model class.

For an affine candidate in represented coordinates,

\[
 g(u)=Wu+b,
\]

we obtain

\[
 \Delta v_{ij}=W\Delta u_{ij}.
\]

The offset \(b\) cancels. Thus pairwise relations can constrain \(W\), but cannot identify \(b\) without at least one absolute input-output anchor. If the matrix of input secants does not span \(\mathbb R^{d_x}\), only the action of \(W\) on the observed span is constrained. This is a concrete example of why relation data must not be described as automatically recovering all parameters.

For nonlinear \(f\), a secant relation

\[
 \Delta v_{ij}=\phi_Y(f(x_j))-\phi_Y(f(x_i))
\]

is an empirical finite difference. It is not generally equal to a Jacobian-vector product at a known point. Under differentiability and sufficiently small perturbations it may approximate a directional derivative, but the approximation depends on scale, curvature, noise and representation geometry. RECON must not silently substitute a finite difference for a local derivative.

## 5. Candidate model and inference

Let \(\mathcal H_\alpha\) be a declared candidate function class, indexed by architecture/assumption descriptor \(\alpha\), with parameters \(\theta\in\Theta_\alpha\). Inference seeks one or more candidates satisfying an observation-consistency objective such as

\[
 \hat\theta \in \arg\min_{\theta\in\Theta_\alpha}
 \sum_{i\in I_{\rm train}} \ell(g_{\alpha,\theta}(u_i),v_i)
 +\lambda\,\Omega(\theta),
\]

or a relational objective

\[
 \hat\theta \in \arg\min_{\theta\in\Theta_\alpha}
 \sum_{(i,j)\in E_{\rm train}}
 \rho\big(g_{\alpha,\theta}(u_j)-g_{\alpha,\theta}(u_i),\Delta v_{ij}\big)
 +\lambda\,\Omega(\theta).
\]

The loss \(\ell\), relation discrepancy \(\rho\), regulariser \(\Omega\), pair sampling, optimiser and stopping rule must be named in each experiment. These objectives are alternative formulations; the relational objective is not presumed superior. A fair experiment compares them under matched oracle-query and compute budgets.

If absolute outputs are available, relational and absolute losses can be combined, with their weights declared. If only relations are used, additive output offsets may remain unidentifiable.

## 6. Identifiability and equivalence

Three notions must remain distinct:

- **Parameter identifiability:** whether observations and assumptions determine a unique parameter value (or a specified equivalence class).
- **Architecture identifiability:** whether the observations distinguish a candidate architecture from alternatives.
- **Behavioural identifiability:** whether the target function is determined on a stated domain/distribution, up to a stated tolerance.

Neural networks commonly have parameter symmetries. For example, hidden-unit permutations can preserve the represented function; positively homogeneous activations such as ReLU also admit compensating scale transformations across adjacent layers. Therefore exact weight recovery is not a generally valid success criterion unless a canonical parameterisation and sufficient assumptions are supplied.

RECON's default success target is held-out behavioural agreement. Claims of parameter or architecture recovery require separate identifiability analysis.

## 7. Stochastic oracles

For stochastic systems, model the oracle as a conditional distribution

\[
 Y\sim P(\cdot\mid X=x,c,s),
\]

where \(c\) captures context and \(s\) captures declared sampling settings. A single observed response is one draw, not the conditional mean. Repeated queries, uncertainty estimates, and stochastic evaluation metrics are required. Pairwise output differences across independent draws can mix input effects with sampling noise; pairing and replication design must be explicit.

## 8. Validation target

Let \(P_{\rm eval}\) be an evaluation distribution or a finite held-out test set not used for fitting, model selection, or early stopping. A behavioural claim must state the metric and tolerance, for example

\[
 \mathbb E_{x\sim P_{\rm eval}}[d(g(\phi_X(x)),\phi_Y(f(x)))]\leq\varepsilon.
\]

Empirical test error is an estimate, not a proof of the population bound. Report sample count, sampling method, uncertainty interval where appropriate, per-output diagnostics, and distribution shift limitations. Do not reuse training observations as validation evidence.

## 9. Research question

The central falsifiable question is:

> Under controlled observation budgets and declared candidate classes, does constructing and using an explicit relational vector graph improve reconstruction quality, sample efficiency, robustness, identifiability diagnostics, or uncertainty calibration compared with methods that operate directly on the same absolute observations?

A positive answer requires ablation and baseline experiments. A negative result is scientifically useful and must be retained.

## 10. Current implementation boundary

Version 0.1 implements only representation metadata, observations, pairwise secant construction and algebraic graph checks. It does not yet solve the optimisation problems above. The mathematical objectives are specifications for future implementations, not claims about current code.
