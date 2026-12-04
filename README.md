# astro_statistics_assistant

[![CI](https://github.com/astro-jingtao/astro_statistics_assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/astro-jingtao/astro_statistics_assistant/actions/workflows/ci.yml)

## Installation

The runtime dependencies are declared in `setup.py` (numpy, scipy, matplotlib, pandas, astropy, statsmodels, `scikit-learn>=1.6`, emcee, numpyencoder):

```bash
pip install -e .
```

or, with conda:

```bash
conda install -c conda-forge numpy scipy matplotlib pandas statsmodels astropy scikit-learn emcee numpyencoder
```

`sklearnex` (Intel) acceleration is optional: it is used automatically when it is importable.

## Development

The project lints with ruff and type-checks with mypy:

```bash
ruff format .       # format (also the Python code in docstrings and example notebooks)
ruff check .        # lint (configuration in ruff.toml)
mypy src/asa/       # type check (configuration in mypy.ini)
pytest test/        # test suite (the numerical `probe` tests are deselected by default: pytest -m probe)
```

The same gates run on GitHub Actions (`.github/workflows/ci.yml`) on every push and pull request, with ruff (0.17.2) and mypy (1.14.1) pinned.

## 🛠️ Development Setup for Jupyter Notebooks

To keep the repository lightweight and ensure clean code reviews, this project uses **`nbstripout`**. 

This tool acts as a "transparent filter":
- **On Commit:** It automatically strips outputs (images, tables, etc.) so they aren't saved to the Git history.
- **On Local:** Your local `.ipynb` files **remain unchanged**, keeping all your plots and results intact.

### 1. Prerequisites
Ensure you have `nbstripout` installed in your environment:
```bash
pip install nbstripout
```

### 2. One-time Configuration

After cloning the repository, you **must** run the following commands in your terminal to activate the local Git filter. This only needs to be done once per machine.

```bash
# Set up the 'clean' filter (removes outputs when you 'git add')
git config filter.nbstripout.clean "nbstripout"

# Set up the 'smudge' filter (keeps files as-is when you 'git checkout')
git config filter.nbstripout.smudge cat

```

---

*Note: If you attempt to commit without having `nbstripout` installed or configured, Git will throw an error to prevent accidental upload of heavy output data.*