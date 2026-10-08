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

# Type checking (mypy cache is present in .mypy_cache/)
mypy asa/
```

No build step is required — this is a pure-Python library installed via `pip install -e .`.

**Jupyter notebooks**: The repo uses `nbstripout` as a git filter to strip notebook outputs on commit while keeping local outputs intact. After cloning, run the one-time setup:
```bash
git config filter.nbstripout.clean "nbstripout"
git config filter.nbstripout.smudge cat
```
Committing without `nbstripout` installed will cause git to error.

## Architecture

Detailed architecture documentation is in [docs/architecture.md](docs/architecture.md). Read that file to understand the data layer, linear regression, plotting, core statistical utilities, ML/feature selection modules, and key coding conventions used throughout the codebase.

## Autonomous-run byproducts

Byproducts of autonomous-execution runs (ledger `state.md`, final report) always go to the private root `.claude/private/autonomous/` in this project — never to the public `.claude/autonomous/` root, and never committed to the repository. Standing rule decided at the 2026-10-08 handshake.
