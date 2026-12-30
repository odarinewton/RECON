# Cross-disciplinary leads

Ideas from other fields for the problems RECON actually has. Each entry says what it offers, the first experiment to run and what would count as failure. References were checked against their sources in December 2026. "My inference" marks a connection that no cited paper makes.

## The problems
- **B1 Assignment:** grouping measured kinks into units without false splits or merges.
- **B2 Under-determination:** directions that kinks cannot fix.
- **B3 Certificates:** small hidden regions and false positives (see [verification findings](VERIFICATION_FINDINGS.md)).
- **B4 Depth:** how errors grow from layer to layer.
- **B5 Smooth activations:** where kinks do not exist.
- **B6 Meaning:** what "recovering the network" can be claimed to mean.

## 1. Multi-model fitting (computer vision), for B1
J-Linkage clusters points by the set of randomly sampled model hypotheses each point supports (Toldo and Fusiello, ECCV 2008, LNCS 5302:537-547); T-Linkage softens those preference sets (Magri and Fusiello, CVPR 2014). Later work notes that J-Linkage tends to fragment structures, the same failure as our false splits.
- **First experiment (the fair test of the relation graph):** on teachers with known truth, compare bend-graph, RANSAC-style and preference-set assignment by the adjusted Rand index of kinks against true units, at equal queries.
- **Failure:** the graph does not beat preference clustering. It is then reported as such.

## 2. Ensembles and sloppy models (systems biology), for B2 and B3
Gutenkunst et al. (PLoS Comput. Biol. 3(10):e189, 2007) found a few stiff and many sloppy parameter combinations in fitted biological models and argued for judging models by predictions. Our value-fit restarts already produce an ensemble of equally good fits.
- **First experiment:** query where ensemble members disagree most and compare, per query, how well that catches the doctored caps in the verification experiment against random points, which fail below a fraction of about 1e-4.
- **Failure:** disagreement is no better than random.

## 3. Learning from counterexamples (automata learning), for B3
Angluin (Information and Computation 75:87-106, 1987) learns exactly from a teacher that answers membership and equivalence queries, each counterexample refining the hypothesis, and notes that random sampling can stand in for the equivalence teacher. Our verify-and-search loop is that scheme, and the rule-of-three bound we report is the sampling guarantee. What remains is using a counterexample to localise the faulty unit, not just to add search lines.
- **First experiment:** bisect from a failing point toward the nearest boundary the candidate lacks.

## 4. Layer peeling (geophysics), for B4
Recovering a layered medium one layer at a time from its reflection response dates to the 1980s (Bruckstein, Levy and Kailath, SIAM J. Appl. Math. 45(2):312-335, 1985). The same literature shows that plain peeling is unstable under noise because errors magnify with depth, and that thresholds set from an error-magnification estimate stabilise it (Bruckstein, Kailath, Koltracht and Lancaster, SIAM J. Matrix Anal. Appl. 12(1):24-40, 1991).
- **First experiment:** add output noise, measure recovery error against depth, and test per-layer acceptance thresholds derived from each solve's conditioning.
- **Failure:** conditioning does not predict the error.

## 5. Tropical geometry, for B1 and B4
Zhang, Naitzat and Lim (ICML 2018, PMLR 80) show ReLU networks are tropical rational maps whose decision boundaries lie on tropical hypersurfaces; Balestriero and Baraniuk give the spline view (ICML 2018). **My inference:** the bend relation tested in `assign.py` is the local form of the balancing condition of such hypersurfaces. If so it should extend to units of deeper layers, and region counts from the dual polytope bound how many regions can exist.
- **First experiment:** test the relation numerically at junctions of a three-hidden-layer teacher.
- **Failure:** it breaks at depth three, and deeper layers need a different edge relation.

## 6. Identifiability theory, for B6
Phuong and Lampert (ICLR 2020) show that for non-increasing widths, permutation and positive rescaling are the only function-preserving transformations of ReLU networks, with the scope stated in the paper. Stock and Gribonval (arXiv:2107.09370) and Grigsby et al. (arXiv:2209.04036) study the geometry of the parameterisation. Our benchmark teachers widen (for example 4 to 5 units), so they fall outside that theorem.
- **First experiment:** add non-increasing teachers (such as 5-5-4-1) and test whether recovered units equal the true units up to permutation and scale.
- **Failure:** they do not, although the theory says they should.

## 7. Hessian methods for smooth activations (approximation theory), for B5
Fornasier, Schnass and Vybiral (Found. Comput. Math. 12(2):229-262, 2012) learn functions of a few linear parameters from point queries using finite-difference gradients and compressed sensing. Fornasier, Klock and Rauchensteiner (arXiv:1907.00485, Constructive Approximation 2022) identify two-hidden-layer networks with smooth activations from finite-difference Hessians and face the same layer-attribution problem. **My inference:** the rank-one jump at a ReLU kink is the distributional counterpart of their rank-one Hessian terms, so one assignment interface could serve both.
- **First experiment:** run a Hessian-subspace step on a tanh teacher through the `assign` interface.

## 8. Piecewise-affine system identification (control engineering), for B1 and B2
ReLU networks are piecewise affine, and identifying piecewise-affine systems is an established field. Roll, Bemporad and Ljung (Automatica 40(1):37-50, 2004) give a mixed-integer formulation with a global optimum; an algebraic route based on polynomial factorisation is due to Vidal and co-authors (details not re-verified).
- **First experiment:** solve small teachers exactly with a mixed-integer program to measure the optimality gap of the graph-and-fit pipeline.
- **Failure:** it is intractable beyond toy size, and then serves only as a yardstick.

## 9. Statistical physics of learning, for B6
Aubin et al. (NeurIPS 2018, arXiv:1806.05451) study two-layer teacher-student networks learned from random samples and find regimes where known efficient algorithms fall short of what is statistically possible. RECON chooses its inputs, so the precise question is how much of that gap adaptivity closes. This is a framing for H1b, not an experiment.

## 10. Arrangement complexity, for planning
Hanin and Rolnick (NeurIPS 2019, arXiv:1906.00904) show typical deep ReLU networks have far fewer activation regions than the worst case, governed by the neuron count and the input dimension, not exponential in depth, and relate regions to arrangements of bent hyperplanes. Cost therefore grows with input dimension whatever the depth, which fits our larger-teacher failures.
- **First experiment:** compare the number of regions our search finds with the expected count, as a coverage estimate.

## 11. Side channels (security), for oracle design
Batina et al. (USENIX Security 2019) recovered structure, activations and weights of networks on embedded hardware through electromagnetic and timing channels; Maia et al. (USENIX Security 2022) recovered topology from GPU power-cable emissions. The activation pattern per query is exactly what kink-hunting spends queries to find.
- **First experiment, on models you own:** measure how many queries are saved if the pattern is revealed, and argue for constant-time implementations. Only on systems you are authorised to test.

## 12. Validation by ground truth (neuroscience), for B6
Jonas and Kording (PLoS Comput. Biol. 13(1):e1005268, 2017) applied standard neuroscience analyses to a microprocessor with known ground truth and found they did not explain it. RECON uses teachers for the same reason. Beyond input and output, a stronger check is whether recovered internal features match the teacher's hidden activations up to permutation, scale and sign.
- **First experiment:** regress the true hidden activations on the recovered features.

## 13. Revealed preference (economics), a wildcard for B3
Afriat's theorem (1967) and Varian's nonparametric demand analysis (1982) decide by a linear program whether finite data are consistent with some concave piecewise-linear function and give bounds on responses at unobserved points (bibliographic details not re-verified). **My inference:** every ReLU network is a difference of two convex piecewise-linear functions, so an analogous consistency-and-bounds program might give certified bounds between queries. Speculative.
- **First experiment:** for convex max-affine oracles, compute the envelope and check the bounds on held-out points.

## Suggested order
1. Lead 1, because it tests the relation-graph hypothesis directly against standard alternatives.
2. Lead 2, because small hidden regions are the weakest part of the current acceptance test.
3. Lead 6, a cheap check that also tells us what we may claim.
4. Lead 4, which needs a noise model first.
5. Lead 7, the route to universality beyond ReLU.
