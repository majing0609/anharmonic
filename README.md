# Anharmonic Workflow Companion Repo

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Code and documentation companion for anharmonic free energy calculations using Atomic Cluster Expansion (ACE) potentials.**

This repository is organized around the **tutorial workflow** in [docs/tutorial.md](docs/tutorial.md). It contains `myace`, a Python package used as a **tooling layer** for data collection, evaluation, and candidate selection inside that workflow.

The main scientific workflow is broader than `myace` itself:

- initial sampling and DFT calculations happen outside this package
- ACE fitting is handled by the ACE/pacemaker ecosystem
- free-energy calculation is handled by `calphy`
- `myace` fills the data and selection steps between them

---

## Quick Start

**Start with the tutorial:** → [docs/tutorial.md](docs/tutorial.md)

This is the main document to read alongside the paper.

The tutorial walks through the complete workflow:
1. Initial ACE potential construction
2. Active learning for potential refinement
3. Free energy calculation via non-equilibrium methods

---

## What is `myace` in this repo?

`myace` provides command-line tools and Python APIs for:

- **Data Collection**: Parse DFT outputs (VASP, LAMMPS, extxyz) into pacemaker-ready DataFrames
- **Active Learning**: Evaluate configurations and select candidates for DFT labeling
- **Workflow Support**: Small utilities used by the tutorial workflow

It is **not** the fitting engine itself. In this repository, `myace` should be read as a supporting package for the tutorial, not as the whole workflow.

---

## Installation

### Prerequisites

`myace` requires the ACE ecosystem:

```bash
# Install the ACE ecosystem first
# Follow the official python-ace / pacemaker guide for your platform
```

### Install MyACE

Using [uv](https://docs.astral.sh/uv/) (recommended):

```bash
# Clone and install
git clone https://github.com/spdkit/anharmonic.git
cd anharmonic
uv sync

# With plotting support
uv sync --extra plotting

# With optional NEP-related helpers
uv sync --extra nep
```

Using pip:

```bash
pip install .
# With plotting support
pip install ".[plotting]"
```

See [docs/installation.md](docs/installation.md) for the exact dependency strategy. In short: install the ACE ecosystem first, then install this repository.

---

## Core Tools

### Command Line

```bash
# Collect data from VASP OUTCAR
uv run collect-data OUTCAR --format vasp --output data.pckl.gzip

# Collect from extxyz directory
uv run collect-data ./xyz_dir/ --format extxyz --ref-energies ref.json -o data.pckl.gzip

# Collect from LAMMPS dump
uv run collect-data dump.lammps --format lammps-dump --lammps-map "1:Ru,2:O" -o data.pckl.gzip

# Evaluate and select candidates for active learning
uv run ace-learn potential.yaml candidates.pckl.gzip --asi potential.asi --select 20 --output-selection-dir selected/
```

### Python API

```python
import myace

# Build dataset from DFT output
df = myace.build_dataset(
    input_path='./OUTCAR',
    format='vasp',
    ref_energies={'Ru': 0.0}
)

# Evaluate and select candidates
evaluated_df, selected_df = myace.evaluate_and_select(
    df=candidates_df,
    potential_file='model.yaml',
    asi_file='model.asi',
    select_n=20
)

# Save/load datasets
myace.io.write(df, 'data.pckl.gzip')
df = myace.io.read('data.pckl.gzip')
```

See [docs/myace.md](docs/myace.md) for the package guide aligned with the tutorial.

---

## Workflow Context

`myace` is part of a larger workflow for computing anharmonic free energies:

```
┌─────────────────────────────────────────────────────────────────┐
│                  ACE Potential Development                       │
├─────────────────────────────────────────────────────────────────┤
│  1. DFT calculations (VASP, etc.)                               │
│  2. Data collection ───────────────► myace (collect-data)       │
│  3. Potential training ────────────► pacemaker                  │
│  4. Active learning loop ──────────► myace (ace-learn)           │
│     └─► Exploration MD (LAMMPS)                                 │
│     └─► Candidate selection                                     │
│     └─► DFT labeling                                            │
│     └─► Retrain                                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                Free Energy Calculation                          │
├─────────────────────────────────────────────────────────────────┤
│  5. Final ACE potential ───────────► calphy                    │
│  6. Non-equilibrium methods                                      │
│  7. Thermodynamic properties                                     │
└─────────────────────────────────────────────────────────────────┘
```

**Main entry point:** [docs/tutorial.md](docs/tutorial.md)

---

## Documentation

- **[Tutorial](docs/tutorial.md)** — Complete workflow for anharmonic free energy calculation
- **[Installation](docs/installation.md)** — Detailed setup instructions
- **[MyACE Guide](docs/myace.md)** — How the package maps onto the tutorial workflow

---

## Project Structure

```
anharmonic/
├── src/myace/            # Source code
│   ├── cli/              # collect-data, ace-learn
│   ├── data_processing.py
│   ├── active_learning.py
│   ├── io.py
│   ├── utils.py
│   ├── plotting.py       # optional plotting support
│   ├── calculators.py    # advanced / optional utilities
│   └── active_state/     # advanced / optional utilities
├── docs/
│   ├── tutorial.md       # main scientific workflow
│   ├── installation.md   # environment and dependency notes
│   └── myace.md          # package guide aligned with the tutorial
├── pyproject.toml
└── README.md
```

---

## Notes for release

- PDF files are kept only as legacy materials; Markdown documents are the primary source of truth
- The repository license follows the Academic Software Licence used by `python-ace`

---

## Acknowledgments

This work builds on the ACE/pacemaker ecosystem:
- [python-ace](https://github.com/ICAMS/python-ace) — ACE potential implementation
- [pacemaker](https://github.com/ICAMS/python-ace) — Potential fitting
- [calphy](https://github.com/ICAMS/calphy) — Free energy calculations
