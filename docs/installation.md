# Installation Guide

This guide explains how to set up `myace` and its dependencies.

---

## Prerequisites

`myace` is a tooling layer for the ACE/pacemaker ecosystem. The repository is public-facing and uses `uv` for environment management, but the ACE stack itself can still be platform-specific.

### Core ACE Dependencies

The ACE ecosystem consists of two main packages:

1. **pyace** — ACE potential implementation and fitting framework
2. **tensorpotential** — Backend for efficient potential evaluation

These packages have specific installation requirements. We recommend following the official installation guide:

> https://github.com/ICAMS/python-ace

**Key notes:**

- ACE packages may require TensorFlow (version depends on your setup)
- Installation via pip or conda is supported
- For GPU acceleration, ensure CUDA compatibility

---

## Installation Strategy

There are two layers of dependencies:

1. **Base repository dependencies**
   - enough for documentation, dataset conversion, parquet loading, and general utilities
2. **ACE ecosystem dependencies**
   - needed for ACE evaluation, gamma scoring, and `ace-learn`

This split is intentional. It keeps the repository lightweight on GitHub while avoiding hard-coded local paths or offline wheel bundles.

---

## Installing MyACE

### Option 1: Using uv (Recommended)

[uv](https://docs.astral.sh/uv/) is a fast, modern Python package manager.

```bash
# Clone the repository
git clone https://github.com/spdkit/anharmonic.git
cd anharmonic

# Create virtual environment and install base dependencies
uv sync

# Or with specific extras
uv sync --extra plotting    # For visualization tools
uv sync --extra dev         # For development dependencies
uv sync --extra nep         # For NEP-related helpers
```

### Option 2: Using pip

```bash
# Clone and install
git clone https://github.com/spdkit/anharmonic.git
cd anharmonic
pip install .

# With extras
pip install ".[plotting]"     # For visualization
pip install ".[dev]"          # For development
pip install ".[plotting,dev]" # Multiple extras
```

### Option 3: Direct from GitHub

```bash
pip install "git+https://github.com/spdkit/anharmonic.git"
```

---

## Dependency Explanation

### Required Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical array operations |
| `pandas` | Standard tabular data structure used across the package |
| `ase` | Atomic simulation environment and file I/O |
| `pyarrow` | Parquet file handling |
| `tqdm` | Progress bars for long operations |

### Optional Dependencies

| Extra | Packages | Purpose |
|-------|----------|---------|
| `plotting` | `plotly` | Interactive visualization of fit metrics |
| `dev` | `pytest`, `ipython` | Testing and development |
| `nep` | `calorine` | Optional NEP-related helpers |

### ACE-Specific Notes

`pyace` and `tensorpotential` are **not** pinned in `pyproject.toml` for two reasons:

- **These are often environment-specific** because of TensorFlow / compiler / CUDA constraints
- **The tutorial should stay readable online** without bundling large offline wheels or vendor code
- **This repository should avoid pretending a single pinned wheel set fits every machine**

In practice, install the ACE ecosystem first, then install this repository:

```bash
# Install ACE ecosystem first (follow pacemaker guide)
pip install pyace tensorpotential

# Then install this repository
uv sync --extra plotting
```

Dataset preparation steps can be used before the ACE stack is fully installed. ACE evaluation steps such as `ace-learn` require `pyace` to be available.

---

## Verification

After installation, verify everything works:

```bash
# Check command-line tools
uv run collect-data --help
uv run ace-learn --help

# Check Python import
uv run python -c "import myace; print(myace.__all__)"
```

Expected output includes the core public names, for example:

```python
['build_dataset', 'evaluate_and_select', 'generate_evaluated_dataset', 
 'create_delta_dataset', 'DeltaCalculator', 'active_learning', 
 'utils', 'io', 'calculators', 'plotting', 'active_state']
```

---

## Common Issues

### TensorFlow Version Conflicts

If you see TensorFlow-related errors:

1. Check your TensorFlow version matches ACE requirements
2. Ensure CUDA compatibility for GPU usage
3. Consider creating a fresh virtual environment

### Import Errors for ACE Packages

If `import pyace` fails:

1. Follow the official installation guide at python-ace repository
2. Ensure environment variables are set correctly
3. Check that compiled extensions are built

### Plotting Not Available

If plotting functions raise errors:

```bash
uv sync --extra plotting
```

---

## Development Setup

For contributing to myace:

```bash
# Clone with development dependencies
git clone https://github.com/spdkit/anharmonic.git
cd anharmonic
uv sync --extra plotting --extra nep --extra dev

# Run tests
uv run pytest

# Format/lint (if configured)
uv run ruff check .
```

---

## Next Steps

- Return to [tutorial.md](tutorial.md) to start the workflow
- See [myace.md](myace.md) for the package guide aligned with the tutorial
