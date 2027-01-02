# RECON public research website

This directory contains the static public-facing research site deployed to GitHub Pages.

## Design references

The site combines:
- [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) for guided, interactive explanations of complex mechanisms.
- [scikit-learn documentation](https://scikit-learn.org/stable/) for structured examples, results, evidence and technical navigation.

See [the full website direction](../WEBSITE_DIRECTION.md) for rationale, scientific wording constraints, information architecture and acceptance criteria.

## Local preview

No build step or package installation is required. Open `index.html` in a browser, or serve this directory with any static file server, for example:

```bash
python -m http.server 8000 --directory interface/site
```

Then visit http://localhost:8000.

## Content and scientific integrity

The site is a presentation layer only. It does not implement RECON inference, extraction or relation-graph algorithms. Numerical claims must remain traceable to committed experiment reports and artifacts in the repository. Illustrative diagrams must be labelled as conceptual; finite held-out verification is not proof of global equivalence.

## Deployment

The workflow at `.github/workflows/pages.yml` publishes this directory to GitHub Pages on pushes to `main` that affect the site or its deployment workflow, and supports manual dispatch.

The repository owner must enable GitHub Pages with **Build and deployment → Source: GitHub Actions** in repository Settings → Pages if Pages has not already been activated. The deployment workflow cannot complete until the Pages service is enabled for the repository.
