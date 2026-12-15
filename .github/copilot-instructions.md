# Copilot Instructions

## Project Overview

- **Project**: rbig — Rotation-Based Iterative Gaussianization
- **Python**: 3.12+
- **Package Manager**: uv
- **Layout**: `src` layout (`src/rbig/`)
- **Testing**: pytest
- **Docs**: MyST (prose and notebooks) and Zensical with mkdocstrings (API reference)

## Build & Test Commands

```bash
uv sync --all-groups   # Install all dependencies
uv run poe test                           # Run the unit tier
uv run ruff check .                 # Lint code
uv run ruff format .                # Format code
```

## Before Every Commit — Mandatory Checklist

**All checks must pass before any commit.** CI runs them on the entire repo, so always run the commands below from the repo root.

```bash
# 1. Tests — zero failures required
uv run poe test        # the unit tier; `uv run poe test-docs` too

# 2. Lint — run on the ENTIRE repo (includes tests/)
uv run ruff check .

# 3. Format check — run on the ENTIRE repo
uv run ruff format --check .

# 4. Types
uv run poe typecheck
```

> **Common pitfall**: Running `ruff check src/` instead of `ruff check .` misses import-sorting errors in `tests/`. The CI workflow runs `ruff check .`. Always use `.` (repo root), not a subdirectory.

## Key Directories

| Path | Purpose |
|------|---------|
| `src/rbig/_src/` | Main package source code |
| `tests/` | Test suite |
| `docs/` | Documentation (MyST) |
| `docs/notebooks/` | Jupyter notebooks |

## Behavioral Guidelines

### Do Not Nitpick
- Ignore style issues that linters/formatters catch (formatting, import order, quote style)
- Don't suggest changes to code you weren't asked to modify
- Match existing patterns even if you'd do it differently

### Always Propose Tests
When implementing features or fixing bugs:
1. Write a test that verifies the expected behavior
2. Implement the change
3. Verify the test passes

### Never Suggest Without a Proposal
Bad: "You should add validation here"
Good: "Add validation here. Proposed implementation:"
```python
if value < 0:
    raise ValueError("Value must be non-negative")
```

### Simplicity First
- No abstractions for single-use code
- No speculative features beyond what was asked
- If 200 lines could be 50, propose the simpler version

### Surgical Changes
- Only modify lines directly related to the request
- Don't refactor adjacent code
- Don't add docstrings/comments to code you didn't change
- Remove only imports/functions that YOUR changes made unused

## Plans

Plans and design documents go in `.plans/` (gitignored, never committed). Track work via GitHub issues, not committed plan files.

## PR Review Comments

When addressing PR review comments, always resolve each comment thread after fixing it via the GitHub API. Do not leave addressed comments unresolved.

## Code Review

For all code review tasks, follow the guidance in `/CODE_REVIEW.md`.
