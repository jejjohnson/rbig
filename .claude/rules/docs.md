---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site: [mystmd](https://mystmd.org) builds the prose and the notebooks (`docs/myst.yml`), and [Zensical](https://zensical.org) with mkdocstrings builds the API reference from `docs/api/` (`mkdocs.yml`), served at `/reference/`. `docs/README.md` explains the split.

- **Build the site and check every link**: `uv run poe docs`
- **Preview it**: `uv run poe docs-serve`
- **Deploy**: the `.github/workflows/pages.yml` workflow deploys on every push to `main`

A page is built only once it is in the `toc` of `docs/myst.yml`. The prose is MyST: write `:::{note} Title`, never `!!! note`, which MyST prints as plain text, and link to an API object with ``[`AnnealedRBIG`](xref:api#rbig.AnnealedRBIG)``.

When writing docstrings, use **NumPy style**, as the whole package does and as `mkdocs.yml` renders it.

Notebooks in `docs/` may be stored as `.ipynb` files or as `jupytext`-paired `.py` files.
