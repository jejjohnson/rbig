# =============================================================================
# RBIG Makefile
# =============================================================================
#
# PREREQUISITES:
#   - uv installed  (https://github.com/astral-sh/uv)
#   - git available in PATH
#   - Copy .env.example to .env and fill in any overrides (optional)
#
# QUICK START:
#   make help          # Show all available commands
#   make install       # Install all dependency groups
#   make test          # Run tests
#   make lint          # Lint with ruff
#   make format        # Format with ruff
#
# =============================================================================

# ---------------------------------------------------------------------------
# .env support
# Silently include the .env file; missing file is fine - guard targets catch it.
# ---------------------------------------------------------------------------
-include .env
ifneq (,$(wildcard .env))
ENV_VARS := $(shell grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env | cut -d= -f1 | xargs)
export $(ENV_VARS)
endif

# ---------------------------------------------------------------------------
# Calculated variables
# ---------------------------------------------------------------------------
GIT_HASH := $(shell git rev-parse --short HEAD 2>/dev/null || echo "unknown")
PKG_VERSION := $(shell grep -E '^version\s*=' pyproject.toml 2>/dev/null \
	| sed -E 's/.*"([^"]+)".*/\1/' || echo "unknown")

# ---------------------------------------------------------------------------
# Paths (override via .env or command line)
# ---------------------------------------------------------------------------
PKGROOT ?= rbig

# ---------------------------------------------------------------------------
# ANSI colours
# ---------------------------------------------------------------------------
BLUE   := \033[36m
YELLOW := \033[33m
GREEN  := \033[32m
RED    := \033[31m
RESET  := \033[0m

# ---------------------------------------------------------------------------
# Guard pattern — usage: add check-env-VARNAME as a prerequisite
# Example:  my-target: check-env-MY_VAR
# ---------------------------------------------------------------------------
check-env-%:
	@if [ -z "$($*)" ]; then \
		printf "$(RED)>>> $* is not set.$(RESET)\n"; \
		printf "$(YELLOW)   Add it to .env or pass inline: make <target> $*=value$(RESET)\n"; \
		exit 1; \
	fi

# ---------------------------------------------------------------------------
# Phony declarations
# ---------------------------------------------------------------------------
.PHONY: test test-docs test-extended test-all help install init lint format test-cov \
 precommit build clean version \
 docs docs-serve docs-deploy docs-clean \
 uv-format uv-lint uv-test uv-pre-commit uv-sync

.DEFAULT_GOAL := help

# ===========================================================================
##@ Meta
# ===========================================================================

help: ## Show this help menu
	@printf "$(YELLOW)RBIG$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@awk 'BEGIN {FS = ":.*##"; printf ""} \
	     /^[a-zA-Z_-]+:.*?##/ { printf "  $(BLUE)%-18s$(RESET) %s\n", $$1, $$2 } \
	     /^##@/ { printf "\n$(YELLOW)%s$(RESET)\n", substr($$0, 5) } ' \
	     $(MAKEFILE_LIST)

version: ## Display package version and git hash
	@printf "$(YELLOW)Version Info$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@printf "$(GREEN)Package : $(PKG_VERSION)$(RESET)\n"
	@printf "$(BLUE)Git hash: $(GIT_HASH)$(RESET)\n"

# ===========================================================================
##@ Setup
# ===========================================================================

install: ## Install all dependency groups via uv + pre-commit hooks
	@printf "$(YELLOW)>>> Installing all dependencies...$(RESET)\n"
	uv sync --all-extras --all-groups
	uv run pre-commit install
	@printf "$(GREEN)>>> Installation complete!$(RESET)\n"

init: ## Bootstrap .env from .env.example (skip if .env already exists)
	@if [ -f .env ]; then \
		printf "$(YELLOW)>>> .env already exists — skipping.$(RESET)\n"; \
	else \
		cp .env.example .env; \
		printf "$(GREEN)>>> .env created from .env.example$(RESET)\n"; \
	fi

# ===========================================================================
##@ Quality
# ===========================================================================

lint: ## Lint code with ruff (no auto-fix) — entire repo
	@printf "$(YELLOW)>>> Running ruff check...$(RESET)\n"
	uv run --group dev ruff check .
	@printf "$(GREEN)>>> Lint passed!$(RESET)\n"

format: ## Format code with ruff (format + auto-fix) — entire repo
	@printf "$(YELLOW)>>> Running ruff format + fix...$(RESET)\n"
	uv run --group dev ruff format .
	uv run --group dev ruff check --fix .
	@printf "$(GREEN)>>> Format complete!$(RESET)\n"

# ===========================================================================
##@ Testing
# ===========================================================================

test: ## 🧪 Run the unit tier: unmarked tests, no coverage
	@printf "$(YELLOW)>>> Running the unit tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run unit
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-docs: ## 📚 Run the tests that read a README, a page or a notebook
	@printf "$(YELLOW)>>> Running the docs tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run docs
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-extended: ## 🐢 Run the slow and integration tests (CI runs them after the merge)
	@printf "$(YELLOW)>>> Running the extended tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run extended
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-all: ## 🧪 Run every tier, validation included
	@printf "$(YELLOW)>>> Running every test...$(RESET)\n"
	uv run --script .github/scripts/ci.py run all
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-cov: ## Run tests with coverage report
	@printf "$(YELLOW)>>> Running tests with coverage...$(RESET)\n"
	uv run pytest -v --cov=$(PKGROOT) --cov-report=term-missing --cov-report=xml
	@printf "$(GREEN)>>> Coverage report generated!$(RESET)\n"

# ===========================================================================
##@ Pre-commit
# ===========================================================================

precommit: ## Run pre-commit hooks on all files
	@printf "$(YELLOW)>>> Running pre-commit...$(RESET)\n"
	uv run pre-commit run --all-files
	@printf "$(GREEN)>>> Pre-commit passed!$(RESET)\n"

# ===========================================================================
##@ Build
# ===========================================================================

build: ## Build Python wheel and sdist
	@printf "$(YELLOW)>>> Building package...$(RESET)\n"
	uv build
	@printf "$(GREEN)>>> Build complete — see dist/$(RESET)\n"

clean: ## Remove build artefacts and cache directories
	@printf "$(YELLOW)>>> Cleaning up...$(RESET)\n"
	rm -rf dist/ build/ .eggs/ *.egg-info
	rm -rf .pytest_cache/ .ruff_cache/ .mypy_cache/
	rm -f .coverage coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf site/
	@printf "$(GREEN)>>> Clean complete!$(RESET)\n"

# ===========================================================================
##@ Docs
# ===========================================================================

docs: ## Build documentation with mkdocs
	uv run --group docs mkdocs build --strict

docs-serve: ## Serve documentation locally
	uv run --group docs mkdocs serve

docs-deploy: ## Deploy documentation to GitHub Pages
	uv run --group docs mkdocs gh-deploy --force

docs-clean: ## Remove built docs (site/ directory)
	@printf "$(YELLOW)>>> Cleaning built documentation...$(RESET)\n"
	rm -rf site/
	@printf "$(GREEN)>>> Documentation cleaned.$(RESET)\n"

# ===========================================================================
##@ Aliases (backwards compatibility)
# ===========================================================================

uv-format: format ## (alias) Run ruff formatter
uv-lint: lint ## (alias) Run ruff check
uv-test: test-cov ## (alias) Run tests
uv-pre-commit: precommit ## (alias) Run pre-commit hooks
uv-sync: ## Update lock file and sync dependencies
	@printf "$(YELLOW)>>> Updating and syncing dependencies with uv...$(RESET)\n"
	uv lock --upgrade
	uv sync --all-extras --all-groups
	@printf "$(GREEN)>>> uv environment synchronized.$(RESET)\n"
