# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        metalog-jax Development Makefile                       ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║ One entry point for humans, agents and CI. Every target runs through         ║
# ║ `uv run --locked`, so a local run uses the versions GitHub Actions uses.     ║
# ║ Override any setting on the command line: `make test TESTS=tests/unit`,      ║
# ║ `make test TEST_WORKERS=4`.                                                  ║
# ║                                                                              ║
# ║ The gate has three tiers, each including the one before it:                  ║
# ║   check-fast    after every change                                           ║
# ║   quality-gate  before pushing                                               ║
# ║   check         before a pull request                                        ║
# ║ `make monitor` holds the checks whose verdict depends on the outside world.  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

.DEFAULT_GOAL := help
SHELL := bash

# ══════════════════════════════════════════════════════════════════════════════
# Settings (override on the command line)
# ══════════════════════════════════════════════════════════════════════════════

RUN := uv run --locked

PACKAGE := metalog_jax
TESTS := tests
# The property-based tests, which `make test-property` runs on their own
PROPERTY_TESTS := tests/property
# What test, test-quick and lowest-deps give pytest: the suite without the property
# tests, or exactly the path that TESTS names (`make test-quick TESTS=tests/property`)
SUITE = $(TESTS)/ $(if $(filter tests tests/,$(TESTS)),--ignore=$(PROPERTY_TESTS))
# The copula subpackage, held to its own floor below
COPULA := $(PACKAGE)/copula
# The oldest supported Python, from requires-python in pyproject.toml
PYTHON_MIN := $(shell sed -n 's/^requires-python *= *">= *\([0-9.]*\).*/\1/p' pyproject.toml)
# The dependency group that holds pytest and the test tools
TEST_GROUP := test
# Worker processes for the test suite (pytest-xdist). Each worker is its own
# process with its own JAX compilations, and one test file can reach 1-2 GB, so
# the default suits an 8 GB laptop; raise it where there is more memory
# (`make test TEST_WORKERS=4`, or `auto` for one per core). 0 runs the suite in
# a single process, without workers.
TEST_WORKERS := 2
# A file's tests stay on one worker: test files cache fitted models at module
# level, and some patch settings and clear JAX's caches for their own tests.
XDIST_FLAGS = -n $(TEST_WORKERS) --dist loadfile
BUILD_DIR := build
DIST_DIR := dist

DOCS_DIR := docs
DOCS_SOURCE := $(DOCS_DIR)/source
DOCS_BUILD := $(DOCS_DIR)/build
DOCS_PORT := 5337

# Runtime dependencies to license-check: the base install from uv.lock, without
# dependency groups (dev/docs/security tools) or the gpu extra (NVIDIA CUDA wheels)
RUNTIME_PKGS = $(shell uv export --frozen --no-default-groups --no-emit-project --no-hashes --no-header --no-annotate --format requirements.txt | sed -E 's/[ =;].*//' | sort -u)

# Local CI with act. Map runner labels to images with ACT_FLAGS, for example
# ACT_FLAGS="-P ubuntu-latest=<runner-image>".
CI_WORKFLOW := .github/workflows/quality-gate.yml
ACT_FLAGS :=

# ══════════════════════════════════════════════════════════════════════════════
# Policy (every exception carries a reason and a date)
# ══════════════════════════════════════════════════════════════════════════════

# Complexity budget: no block worse than B, modules and average A
XENON_FLAGS := --max-absolute B --max-modules A --max-average A
BANDIT_FLAGS := --severity-level high --confidence-level high

# The copula's own floor for branch coverage and docstring coverage, on top of the
# whole-package floors in pyproject.toml, so a well-covered rest of the package
# can't hide an under-tested copula. CI runs the copula-* targets, so it uses
# this number too.
COPULA_COVERAGE_MIN := 95

# Licenses allowed for runtime dependencies (what ships to users)
LICENSE_ALLOWED := MIT;BSD;Apache;PSF;Python Software Foundation;ISC;Unlicense;Public Domain;CC0;Zlib;Historical Permission Notice and Disclaimer;Mozilla Public License;Academic Free License;0BSD

# Registry rulesets for the monitoring scan. Their content changes daily, so they
# stay out of the deterministic gate. Exclude a noisy rule by ID, with a reason,
# rather than filtering by severity: Semgrep's --severity filter silently drops
# rules that declare HIGH or CRITICAL.
SEMGREP_REGISTRY_RULESETS := p/python p/security-audit p/owasp-top-ten p/cwe-top-25 p/secrets
SEMGREP_EXCLUDED_RULES :=

# Vulnerabilities accepted after review, as advisory IDs. Above each entry, state
# why it cannot be fixed or cannot be exploited here; remove it as soon as a fixed
# version can be locked. `make audit-deps` fails once AUDIT_REVIEW_BY (YYYY-MM-DD)
# has passed.
AUDIT_IGNORES :=
AUDIT_REVIEW_BY :=

.PHONY: help install format format-check lint typecheck interrogate \
        copula-interrogate pydoclint zizmor zizmor-online radon radon-mi radon-cc \
        xenon vulture test copula-coverage test-quick test-property doctest coverage-html \
        lowest-deps semgrep semgrep-registry bandit audit-deps sbom \
        security license-check build docs docs-html docs-serve docs-live docs-clean \
        docs-rebuild notebooks check-fast quality-gate check monitor ci ci-list \
        ci-local clean

##@ Help

help: ## Show this help.
	@awk 'BEGIN {FS = ":.*## "} \
	  /^##@/ {printf "\n%s\n", substr($$0, 5)} \
	  /^[a-zA-Z0-9_-]+:.*## / {printf "  %-17s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf '\nTypical workflows\n'
	@printf '  %-17s %s\n' "After a change" "make check-fast" "Before pushing" "make quality-gate" \
	  "Before a PR" "make check" "Numerics changes" "make test-property" "Full CI run" "make ci" \
	  "Daily, in CI" "make monitor" "Docs work" "make docs-live"

##@ Setup

install: ## Install every dependency group exactly as locked in uv.lock.
	uv sync --locked --all-groups

##@ Code quality

COPULA_INTERROGATE = $(RUN) interrogate --fail-under $(COPULA_COVERAGE_MIN) $(COPULA)/

format: ## Auto-format the package and tests with Ruff.
	$(RUN) ruff format $(PACKAGE)/ $(TESTS)/

format-check: ## Fail if any file needs formatting.
	$(RUN) ruff format --check $(PACKAGE)/ $(TESTS)/

lint: ## Ruff linter; changes nothing.
	$(RUN) ruff check $(PACKAGE)/ $(TESTS)/

typecheck: ## ty type checker.
	$(RUN) ty check

interrogate: ## Docstring coverage (threshold in pyproject.toml), and the copula's own.
	$(RUN) interrogate $(PACKAGE)/
	$(COPULA_INTERROGATE)

copula-interrogate: ## Docstring coverage of the copula on its own (COPULA_COVERAGE_MIN).
	$(COPULA_INTERROGATE)

pydoclint: ## Docstrings agree with signatures (Google style).
	$(RUN) pydoclint $(PACKAGE)/

zizmor: ## Offline security audit of the GitHub Actions workflows.
	$(RUN) zizmor --offline .github/

##@ Code metrics

radon: radon-mi radon-cc ## Maintainability index and cyclomatic complexity (report only).

radon-mi: ## Maintainability index per module (report only).
	$(RUN) radon mi $(PACKAGE)/ -s

radon-cc: ## Cyclomatic complexity per block (report only).
	$(RUN) radon cc $(PACKAGE)/ -s --average

xenon: ## Fail when complexity exceeds the budget (block B, module A, average A).
	$(RUN) xenon $(XENON_FLAGS) $(PACKAGE)/

vulture: ## Dead code (settings and exceptions in pyproject.toml).
	$(RUN) vulture

##@ Testing

COPULA_COVERAGE = $(RUN) coverage report --include='$(COPULA)/*' \
	--fail-under=$(COPULA_COVERAGE_MIN)

test: ## Tests but the property tests, with branch coverage, on TEST_WORKERS processes; fails under the floor in pyproject.toml or the copula's.
	$(RUN) pytest $(SUITE) $(XDIST_FLAGS) \
		--cov=$(PACKAGE) \
		--cov-report=term \
		--cov-report=xml:coverage.xml \
		--cov-report=html:coverage_html
	$(COPULA_COVERAGE)

copula-coverage: ## The copula's own branch coverage, from the last coverage run's data.
	$(COPULA_COVERAGE)

test-quick: ## The same tests without coverage (faster iteration), on TEST_WORKERS processes.
	$(RUN) pytest $(SUITE) $(XDIST_FLAGS)

# Most of the time of the property tests goes into compiling, so they keep JAX's
# compiled programs in this git-ignored folder, as CI does: later runs take about
# half the time. `make clean` removes it.
test-property: export JAX_COMPILATION_CACHE_DIR ?= .jax-cache
test-property: export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS ?= 0
test-property: ## Property-based tests, on TEST_WORKERS processes: run before a PR that touches numerics.
	$(RUN) pytest $(PROPERTY_TESTS)/ $(XDIST_FLAGS)

doctest: ## Run the examples in docstrings.
	$(RUN) pytest --doctest-modules $(PACKAGE)/

coverage-html: test ## Open the HTML coverage report.
	@if command -v open > /dev/null 2>&1; then \
		open coverage_html/index.html; \
	elif command -v xdg-open > /dev/null 2>&1; then \
		xdg-open coverage_html/index.html; \
	else \
		echo "Coverage report available at: coverage_html/index.html"; \
	fi

##@ Security

semgrep: ## SAST with the project's own rules (.semgrep.yml).
	$(RUN) semgrep scan --metrics=off --error --no-git-ignore \
		--config=.semgrep.yml $(PACKAGE)/

bandit: ## Security linter.
	$(RUN) bandit -r $(PACKAGE)/ $(BANDIT_FLAGS)

sbom: ## CycloneDX and SPDX SBOMs plus a vulnerability scan (requires syft, grype).
	@if command -v syft > /dev/null 2>&1; then \
		echo "Generating CycloneDX SBOM..."; \
		syft scan dir:.venv -o cyclonedx-json=sbom-cyclonedx.json; \
		echo "Generating SPDX SBOM..."; \
		syft scan dir:.venv -o spdx-json=sbom-spdx.json; \
	else \
		echo ""; \
		echo "WARNING: syft not installed. Install with:"; \
		echo "  curl -sSfL https://raw.githubusercontent.com/anchore/syft/main/install.sh | sh -s -- -b /usr/local/bin"; \
		exit 1; \
	fi
	@if command -v grype > /dev/null 2>&1; then \
		echo "Scanning for vulnerabilities..."; \
		grype sbom:sbom-cyclonedx.json -o table || true; \
	else \
		echo ""; \
		echo "WARNING: grype not installed. Install with:"; \
		echo "  curl -sSfL https://raw.githubusercontent.com/anchore/grype/main/install.sh | sh -s -- -b /usr/local/bin"; \
	fi

security: semgrep bandit zizmor ## Every security check that belongs in the gate.

##@ License compliance

license-check: ## Every runtime dependency in uv.lock must use an allowed license.
	@test -n "$(RUNTIME_PKGS)" || { echo "ERROR: uv export listed no runtime packages"; exit 1; }
	$(RUN) pip-licenses --format=markdown --packages $(RUNTIME_PKGS)
	$(RUN) pip-licenses --packages $(RUNTIME_PKGS) --partial-match --allow-only="$(LICENSE_ALLOWED)"
	@echo "All runtime dependencies have approved licenses!"

##@ Build

build: ## Build the sdist and wheel into dist/.
	uv build --out-dir $(DIST_DIR)

##@ Documentation

docs: docs-html ## Strict Sphinx build (pandoc required).
	@echo "Documentation build complete. Open $(DOCS_BUILD)/html/index.html to view."

docs-html: ## Sphinx HTML from scratch; any warning fails.
	cd $(DOCS_DIR) && $(RUN) sphinx-build -E -W --keep-going -b html source build/html

docs-serve: docs-html ## Serve the HTML docs on localhost:DOCS_PORT.
	$(RUN) python -m http.server $(DOCS_PORT) --bind 127.0.0.1 --directory $(DOCS_BUILD)/html

docs-live: ## Rebuild and reload the docs in the browser while you edit.
	cd $(DOCS_DIR) && $(RUN) sphinx-autobuild source build/html --port $(DOCS_PORT)

docs-clean: ## Delete built documentation.
	rm -rf $(DOCS_BUILD)

docs-rebuild: docs-clean docs ## Clean, then build the documentation.

# Runs copies in a temp dir (basic_usage writes PNGs beside itself) with a throwaway
# Jupyter kernel, so neither docs/source nor your Jupyter setup changes. The docs
# publish the notebooks' stored outputs, so there is no check that they are stripped.
notebooks: ## Execute the docs notebooks top to bottom in a scratch copy.
	@tmp=$$(mktemp -d) && \
		export JUPYTER_DATA_DIR=$$tmp/jupyter JUPYTER_PATH=$$tmp/jupyter && \
		$(RUN) python -m ipykernel install --user --name metalog_jax > /dev/null && \
		cp $(DOCS_SOURCE)/*.ipynb $$tmp/ && \
		for nb in $$tmp/*.ipynb; do \
			$(RUN) jupyter nbconvert --to notebook --execute --output-dir $$tmp/executed $$nb || exit 1; \
		done && \
		rm -rf $$tmp && echo "All notebooks executed."

##@ The gate (verdict depends only on the commit)

check-fast: format-check lint typecheck test ## Inner loop: run after every change.

QUALITY_GATE := check-fast interrogate pydoclint xenon vulture doctest license-check \
                semgrep bandit zizmor
quality-gate: $(QUALITY_GATE) ## Every check that needs no build: run before pushing.
	@echo "All quality checks passed."

check: quality-gate docs notebooks build ## The full gate: must pass before a PR.
	@echo "The full quality gate passed."

ci: install check ## Clean install from the lockfile, then the full gate.

##@ Monitoring (verdict changes with the outside world; needs the network)

# pip-audit is not in a dependency group, so uv runs it as a tool. --disable-pip
# with --require-hashes audits the exported pins without installing anything.
audit-deps: ## Known vulnerabilities in every locked package, tools included.
	@$(if $(strip $(AUDIT_IGNORES)),[[ "$$(date -u +%F)" < "$(AUDIT_REVIEW_BY)" ]] || { \
		echo "audit-deps: the accepted vulnerabilities were due for review on $(AUDIT_REVIEW_BY)"; \
		exit 1; },true)
	@mkdir -p $(BUILD_DIR)
	uv export --locked --quiet --all-groups --all-extras --no-emit-project \
		--format requirements.txt --output-file $(BUILD_DIR)/audit-project.txt
	uv tool run pip-audit --strict --disable-pip --require-hashes \
		--requirement $(BUILD_DIR)/audit-project.txt \
		$(addprefix --ignore-vuln ,$(AUDIT_IGNORES))

semgrep-registry: ## SAST with the public registry rulesets.
	$(RUN) semgrep scan --metrics=off --error --no-git-ignore \
		$(addprefix --config=,$(SEMGREP_REGISTRY_RULESETS)) \
		$(addprefix --exclude-rule=,$(SEMGREP_EXCLUDED_RULES)) $(PACKAGE)/

lowest-deps: ## Tests but the property tests, against the lowest allowed versions on the oldest Python.
	uv run --isolated --resolution lowest-direct --python $(PYTHON_MIN) \
		--group $(TEST_GROUP) pytest $(SUITE) $(XDIST_FLAGS)

zizmor-online: ## Workflow audit including online checks (needs GH_TOKEN).
	$(RUN) zizmor .github/

monitor: audit-deps semgrep-registry lowest-deps ## Run daily and when dependencies change.
	@echo "Monitoring checks passed."

##@ Local CI

ci-list: ## List the CI jobs that act can run.
	act --list --workflows $(CI_WORKFLOW)

# Jobs run one at a time because concurrent jobs share act's tool cache and race
# while setup-uv unpacks uv.
ci-local: ## Run the pull-request workflow locally in Docker with act.
	act pull_request --workflows $(CI_WORKFLOW) --concurrent-jobs 1 $(ACT_FLAGS)

##@ Cleanup

clean: ## Delete build artifacts and caches.
	rm -rf $(DIST_DIR)/
	rm -rf $(DOCS_BUILD)/
	rm -rf coverage_html/
	rm -rf .pytest_cache/
	rm -rf .ruff_cache/
	rm -rf .jax-cache/
	rm -rf .coverage
	rm -rf coverage.xml
	rm -rf sbom-cyclonedx.json
	rm -rf sbom-spdx.json
	rm -rf grype-vulnerabilities.json
	rm -rf semgrep-results.json
	rm -rf bandit-results.json
	rm -rf $(BUILD_DIR)/audit-project.txt
	find . -type d -name "__pycache__" -not -path './.venv/*' -prune -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -not -path './.venv/*' -prune -exec rm -rf {} + 2>/dev/null || true
	@echo "Clean complete."
