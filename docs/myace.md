# MyACE Guide

This repository is organized around the tutorial in [tutorial.md](tutorial.md). This document explains where `myace` fits into that workflow.

---

## Role in the Tutorial

`myace` is used in the tutorial for four practical tasks:

1. convert raw outputs into a standard dataset format
2. load and save that dataset format
3. evaluate candidate structures with an ACE potential
4. select the most useful configurations for the next DFT round

It is therefore best understood as a **workflow support package**.

---

## The Main Entry Points

### Command line

These two commands are the main public interface used by the tutorial:

#### `collect-data`

Build a standard dataset from one of the supported sources:

- VASP outputs
- extxyz directories
- LAMMPS dump files

Example:

```bash
uv run collect-data OUTCAR --format vasp --output collected.pckl.gzip
```

#### `ace-learn`

Evaluate candidate structures with a trained ACE potential and optionally select a subset for DFT labeling.

Example:

```bash
uv run ace-learn model.yaml candidates.pckl.gzip \
    --asi model.asi \
    --select 20 \
    --output-selection-dir selected_for_dft
```

---

## The Core Python API

### `myace.build_dataset(...)`

Create a pandas `DataFrame` from one of the supported input formats.

Typical fields include:

- `name`
- `ase_atoms`
- `energy`
- `forces`
- `stress`
- `energy_corrected`
- `energy_corrected_per_atom`

Example:

```python
import myace

df = myace.build_dataset(
    input_path="OUTCAR",
    format="vasp",
    ref_energies={"Ru": 0.0},
)
```

### `myace.evaluate_and_select(...)`

Evaluate a dataset with an ACE potential and optionally perform candidate selection.

Example:

```python
evaluated_df, selected_df = myace.evaluate_and_select(
    df=df,
    potential_file="model.yaml",
    asi_file="model.asi",
    select_n=20,
    gamma_threshold=5.0,
)
```

---

## Important Modules

### `myace.io`

The I/O layer used across the tutorial.

Most relevant functions:

- `read(...)`
- `write(...)`
- `export_to_extxyz(...)`
- `export_to_vasp(...)`
- `read_gosh_parquet(...)`
- `load_ace_calculator(...)`

`read_gosh_parquet(...)` is especially important for the dataset extraction step in the tutorial.

### `myace.data_processing`

Contains the parsers behind `collect-data`.

Supported sources in the current codebase:

- VASP OUTCAR / vasprun-style inputs through ASE
- extxyz directories
- LAMMPS dump text files

### `myace.active_learning`

Contains the evaluation and D-optimal selection logic behind `ace-learn`.

This module is central for the active learning loop in the tutorial.

### `myace.plotting`

Optional plotting helpers for fit analysis.

Install with:

```bash
uv sync --extra plotting
```

---

## Advanced Modules Kept in the Source Tree

The source tree also contains modules that are **not part of the main tutorial path**, but are still preserved because you chose to bring the full `myace` source into this repository.

These include:

- `myace.calculators`
- `myace.active_state`
- parts of `myace.utils`

Some of these require extra dependencies such as `calorine`, or additional external programs such as LASP.

Treat them as advanced utilities rather than the main public surface of the repository.

---

## Dependency Notes

- dataset preparation can be used with the base project dependencies
- ACE evaluation requires `pyace`
- some advanced NEP helpers require `calorine`

See [installation.md](installation.md) for the installation strategy.

---

## Suggested Reading Order

1. [tutorial.md](tutorial.md)
2. this document
3. source code in `src/myace/`
