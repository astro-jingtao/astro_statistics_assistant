# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`asa` (astro_statistics_assistant) is a Python library for astronomical data analysis, statistics, and ML workflows. It provides pandas-based dataset management with astropy unit support, linear/orthogonal regression, feature selection, correlation analysis, distribution matching, and a comprehensive plotting layer built on matplotlib.

## Development commands

```bash
# Run all tests
pytest test/

# Run a single test file
pytest test/test_utils.py

# Run a specific test class/method
pytest test/test_utils.py::TestUtils::test_list_reshape

# Test files mirror the package layout: test/<subpackage>/ for subpackage
# tests (test/dataset/, test/linear_model/, ...), test/ root for tests of
# top-level modules.

# Type checking (mypy cache is present in .mypy_cache/)
mypy src/asa/
```

No build step is required — this is a pure-Python library installed via `pip install -e .`.

The project's linters are ruff (configured in `ruff.toml`; includes TID252 — imports are absolute, never relative) and mypy (configured in `mypy.ini`; untyped third-party imports are listed there as per-module overrides). Leave `ruff format --check .`, `ruff check .` and `mypy src/asa/` free of findings when committing; `ruff format` also covers the Python code in docstrings and in the `example/` notebooks.

```bash
# Lint
ruff format .
ruff check .

# Numerical probe tests (slow, deselected by default through pytest.ini)
pytest -m probe
```

**Continuous integration**: `.github/workflows/ci.yml` runs the three gates above (ruff 0.17.2 and mypy 1.14.1, pinned) and `pytest test/` on Python 3.9 / 3.12 / 3.13 across Linux, Windows and macOS on every push and pull request; the `probe` tests run in a separate informational job.

**Jupyter notebooks**: The repo uses `nbstripout` as a git filter to strip notebook outputs on commit while keeping local outputs intact. After cloning, run the one-time setup:
```bash
git config filter.nbstripout.clean "nbstripout"
git config filter.nbstripout.smudge cat
```
Committing without `nbstripout` installed will cause git to error.

## Architecture

Detailed architecture documentation is in [docs/architecture.md](docs/architecture.md). Read that file to understand the data layer, linear regression, plotting, core statistical utilities, ML/feature selection modules, and key coding conventions used throughout the codebase.

The `asa-usage` skill under `src/asa/skills/` ships with the package for the library's users and is kept in sync with the code; it is not deployed into this repository's `.claude/skills/` — this is the library's own development, where the source and tests are the reference.

## Autonomous-run byproducts

Byproducts of autonomous-execution runs (ledger `state.md`, final report) always go to the private root `.claude/private/autonomous/` in this project — never to the public `.claude/autonomous/` root, and never committed to the repository. Standing rule decided at the 2026-10-08 handshake.
