---
paths:
  - "tests/**"
---

# Tests

## Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, such as an accuracy test on a known distribution, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: large-n statistical gates against analytic truth, published numbers, another implementation. Tolerances follow `tests/truth.py`; a flaky test gets a wider documented tolerance or a bigger n, never a retry.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

`uv run poe test`, `uv run poe test-docs`, `uv run poe test-extended` and `uv run poe test-all` run the tiers locally. Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`, a ratchet that is never lowered to make a PR pass. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.
