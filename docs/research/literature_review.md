# Literature review: identifiability and black-box reconstruction

**Status:** Initial primary-source pass, not a completed systematic review. Search terms, inclusion criteria and additional related work still need to be recorded before making novelty or priority claims.

## 1. Neural-network identifiability is conditional, not categorically impossible

The literature does not support either extreme claim that neural-network parameters are always recoverable or that they are never recoverable from input-output behaviour.

Bona-Pellissier, Malgouyres and Bachoc (NeurIPS 2022) derive necessary and sufficient geometric conditions for local identifiability of deep ReLU networks from samples. Their framework uses local parameterisation, tangent-space geometry and rank computations. This supports treating identifiability as a property of the specific architecture, parameter point and sample, rather than as a blanket property of neural networks.

Vlačić and Bölcskei (Advances in Mathematics, 2021) analyse affine symmetries induced by activation functions and characterize equivalence classes of networks representing the same function under their stated conditions. The symmetries depend on the nonlinearity; they are not one universal transformation rule.

Martinelli et al. (ICML/PMLR 2024) present Expand-and-Cluster: train multiple overparameterised students to imitate a black-box target, then cluster shared learned weight vectors to recover target layer sizes and weights under the paper's assumptions and experimental settings. Their results include shallow and deep networks. This is directly relevant prior art for black-box parameter recovery and must be treated as a baseline/comparator and a constraint on any RECON novelty claim.

## 2. Consequences for RECON

1. The software must represent identifiability as conditional evidence, not a Boolean property of all networks.
2. Behavioural reconstruction and parameter recovery must be reported separately.
3. Parameter comparisons should account for equivalence transformations where applicable.
4. A graph-informed method must be compared with strong black-box reconstruction methods, including student-based approaches where applicable.
5. RECON's possible contribution is not merely “recovering a network from queries”. The testable candidate contribution is whether an explicit relational-vector-graph representation and an inference procedure that actually uses it provide measurable benefits under controlled budgets.

## 3. Research gap is not yet established

This review does not establish that RECON's proposed relational vector graph is novel. It identifies a research question to investigate. Before claiming novelty, expand the review across:

- system identification and inverse problems;
- neural network realization and parameter identifiability;
- model extraction and black-box function learning;
- knowledge distillation and student ensembles;
- representation geometry and relational learning;
- finite-difference/Jacobian estimation and active query design;
- graph-based constraint systems and matrix recovery.

For each relevant method, compare its information source, assumptions, query requirements, candidate architecture knowledge, optimization objective, identifiability result, and evaluation protocol.

## 4. Primary references

- Bona-Pellissier, J., Malgouyres, F. & Bachoc, F. (2022). *Local Identifiability of Deep ReLU Neural Networks: the Theory*. Advances in Neural Information Processing Systems 35. https://proceedings.neurips.cc/paper_files/paper/2022/hash/b0ae046e198a5e43141519868a959c74-Abstract-Conference.html
- Vlačić, V. & Bölcskei, H. (2021). *Affine symmetries and neural network identifiability*. Advances in Mathematics, 376, 107485. https://doi.org/10.1016/j.aim.2020.107485
- Martinelli, F., Simsek, B., Gerstner, W. & Brea, J. (2024). *Expand-and-Cluster: Parameter Recovery of Neural Networks*. Proceedings of the 41st International Conference on Machine Learning, PMLR 235, 34895–34919. https://proceedings.mlr.press/v235/martinelli24a.html

## Query-based exact and efficient reconstruction (checked December 2026)

- Carlini, Jagielski, Mironov (2020), *Cryptanalytic Extraction of Neural Network Models*: critical-point extraction of ReLU networks from real-valued outputs.
- Canales-Martínez et al. (2023), [arXiv:2310.08708](https://arxiv.org/abs/2310.08708): polynomial-time sign recovery for deep ReLU networks. Later preprints address hard-label outputs.
- Chen, Klivans, Meka (2021), [arXiv:2111.04727](https://arxiv.org/abs/2111.04727): polynomial-time learning of any one-hidden-layer ReLU network from queries, in square loss under Gaussian inputs.
- Rolnick, Kording (2020), [PMLR 119](https://proceedings.mlr.press/v119/rolnick20a.html): deep ReLU reverse engineering up to isomorphism under stated assumptions.
- Chen, Gollakota, Klivans, Meka (2022), [arXiv:2202.05258](https://arxiv.org/abs/2202.05258): hardness results, including for learning constant-depth ReLU networks with label queries, under cryptographic assumptions.

Consequence: no efficient method for every network should be assumed. State the model class, oracle precision and domain for every claim.

Correction: *Reverse-Engineering Deep ReLU Networks* is by Rolnick and Kording, not Long, Sedghi and Sanner as one internal research summary states.
