# RECON research website — direction and information architecture

## Purpose

The RECON website is the public-facing research interface: a clear, visual entry point for people who should not need to understand the repository before they can understand the research. The repository remains the engineering and scientific source of truth. The site should make the work legible, show evidence, and route interested visitors to the underlying methods, artifacts and code.

The design combines two references:

1. **Transformer Explainer** — borrow its guided, interactive explanation of a complex system. RECON visitors should be able to step through the interrogation and reconstruction pipeline and see how each stage relates to the next.
2. **scikit-learn documentation** — borrow its structured presentation of examples, results, practical material and technical documentation. Findings should be organised, reproducible and accompanied by caveats, not reduced to promotional headline numbers.

Reference sites:
- https://poloclub.github.io/transformer-explainer/
- https://scikit-learn.org/stable/

These are design references, not dependencies and not templates to copy.

## Product principle

**Explain the logic interactively; present the evidence rigorously.**

The site has two parallel reading paths:

- **Understand RECON:** plain-language explanations, diagrams, guided pipeline, glossary and use cases.
- **Explore the research:** experiment summaries, quantitative results, protocols, failure modes, limitations, artifacts and source links.

A visitor should be able to understand the purpose without knowing neural-network mathematics. A technical reader should be able to trace every numerical claim to a committed experiment record.

## Scientific positioning — required wording constraints

RECON interrogates an existing callable model or function through controlled input-output queries. It attempts to construct an inspectable candidate whose observable behaviour agrees over a declared domain or evaluation distribution, within stated tolerances.

The site must not describe RECON as:
- a training system for the original model;
- a method that automatically changes or corrects the original model;
- a universal neural-network reconstruction system;
- a method that recovers the original weights merely because a candidate behaves similarly;
- proof of ethicality or discrimination based only on output differences.

Always distinguish behavioural agreement, parameter identifiability, architecture identification and uncertainty. State the model class, oracle assumptions, query budget, validation protocol and known failure modes when reporting results. A finite set of successful checks is evidence over the tested domain, not a proof of global equivalence.

## Proposed information architecture

1. **Home** — one-sentence definition, why black-box inspection is difficult, interactive pipeline preview, selected evidence and clear next actions.
2. **How it works** — guided, interactive stages:
   - interrogate an existing oracle;
   - collect observations and provenance;
   - construct explicit representations and relations;
   - infer a candidate under stated assumptions;
   - compile an executable candidate;
   - independently validate and report uncertainty.
3. **Results** — experiment cards and detail pages. Each result must link to its committed report/artifact and state conditions, baselines, sample counts, metrics and caveats.
4. **Research** — questions, hypotheses, current limitations, planned ablations and literature.
5. **Applications** — model behaviour interrogation, interpretability, auditing, authorised security testing, comparison and replacement of supported black-box functions.
6. **Documentation** — API, mathematical specification, assumptions, architecture, installation and repository.
7. **About / contribute** — project status, collaboration routes, citation and licence.

## Visual and interaction direction

- Scientific editorial layout: calm typography, strong hierarchy, whitespace and restrained colour.
- Interactive architecture diagram: selectable pipeline stages update a concise explanation and highlight the corresponding diagram node.
- Results gallery: compact cards with task, architecture, sample count, metric, status and limitations; filters can be added when the catalogue grows.
- Use real charts and diagrams generated from committed experiment data where feasible. Never invent or interpolate data to make a chart look complete.
- Every chart must expose units, axes, sample counts and a link to its source artifact.
- Respect reduced-motion settings; all interactions must work with keyboard and touch.
- The site must remain readable on mobile and low-bandwidth connections.

## Implementation boundary

The first publication is a static GitHub Pages site in `interface/site/`, with plain HTML, CSS and JavaScript. No framework, backend, analytics, runtime inference or external API dependency is required.

The browser may:
- explain concepts;
- animate or highlight a conceptual pipeline;
- render already-recorded experiment data;
- link to reports and artifacts.

The browser must not:
- implement RECON extraction, inference, relation-graph construction or scientific acceptance logic;
- imply that a conceptual illustration is a measured result;
- silently recompute or reinterpret experimental metrics.

The existing TypeScript interface contracts remain separate. This website is a public research presentation, not a replacement for the typed application interface.

## Publication and maintenance

- GitHub Pages publishes the contents of `interface/site/` using GitHub Actions.
- Site changes are reviewed as repository changes and tracked in version control.
- Result summaries must be updated only after the corresponding report/artifact is committed.
- Each experiment entry should identify the source file and, ideally, the commit or experiment manifest.
- The website must show the date/version of its last content update and link to the canonical repository.

## Acceptance checklist

- [ ] A nontechnical reader can explain what RECON does after reading the first screen and the guided pipeline.
- [ ] A technical reader can reach source code, assumptions, methods and raw experiment artifacts.
- [ ] Each numerical claim links to its evidence.
- [ ] Preliminary, experimental and established findings are visually distinguished.
- [ ] Limitations and negative findings are visible rather than buried.
- [ ] No browser-side scientific inference is introduced.
- [ ] Keyboard, touch, mobile and reduced-motion behaviour are supported.
