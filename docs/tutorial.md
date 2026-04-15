# Anharmonic Free Energy Tutorial

This tutorial provides a detailed guide on calculating anharmonic free energies using non-equilibrium methods with ACE potentials.

---

## Overview

The complete workflow consists of three main stages:

1. **Initial ACE Potential Construction** — Sample structures via on-the-fly MD and train initial potential
2. **Active Learning for Potential Refinement** — Iteratively improve potential quality
3. **Free Energy Calculation** — Use final potential with calphy for thermodynamic properties

---

## 1. Initial ACE Potential Construction

### 1.1 Structure Sampling via On-the-Fly MD

Optimized structures are expanded into supercells and sampled using on-the-fly accelerated NPT molecular dynamics implemented in VASP.

**Key VASP settings:**

- NPT ensemble (`ISIF = 3`)
- Langevin thermostat (`MDALGO = 3`)
- Sampling at the upper end of the target temperature range

**Example INCAR (HCP Ru):**

```text
IBRION = 0
POTIM = 1
NSW = 100000
TEBEG = 2523
TEEND = 2523
MDALGO = 3
ISIF = 3
ISYM = 0
LANGEVIN_GAMMA = 10.0
LANGEVIN_GAMMA_L = 10.0
PMASS = 1000
ML_FF_LMLFF = .T.
ML_FF_ISTART = 0
ML_MB = 3000
```

The trajectory generates diverse configurations containing atomic positions, energies, and forces.

### 1.2 Dataset Extraction

**This is the first step in the tutorial that uses `myace`.**

Process DFT outputs into structured datasets using `fd` and `gosh-adaptor`:

```bash
fd OUTCAR | sort -n | gosh-adaptor -v vasp collect -o collected_vasp_results.parquet
```

Convert into pacemaker-ready DataFrame using myace:

```python
from myace import io

parquet_file_path = "collected_vasp_results.parquet"
ref_energies = {'Ru': 0}

pacemaker_ready_df = io.read_gosh_parquet(parquet_file_path, ref_energies=ref_energies)
pacemaker_ready_df.to_pickle("collected.pckl.gzip", compression="gzip")
```

### 1.3 Initial ACE Potential Training

Train the initial ACE potential using Pacemaker.

**Example `input.yaml` for Ru:**

```yaml
cutoff: 7.0
seed: 42
metadata:
  origin: "Automatically generated input"
potential:
  deltaSplineBins: 0.001
  elements: [ Ru ]
  embeddings: 
    ALL: {
      npot: 'FinnisSinclairShiftedScaled',
      fs_parameters: [ 1, 1, 1, 0.5 ],
      ndensity: 2,
    }
  bonds: 
    ALL: {
      radbase: SBessel,
      radparameters: [ 5.25 ],
      rcut: 7.0,
      dcut: 0.01,
      NameOfCutoffFunction: cos,
    }
  functions:
    number_of_functions_per_element: 400
    UNARY:   { nradmax_by_orders: [ 15, 6, 4, 3, 2, 2 ], lmax_by_orders: [ 0, 3, 3, 2, 2, 1 ]}
    BINARY:  { nradmax_by_orders: [ 15, 6, 3, 2, 2, 1 ], lmax_by_orders: [ 0, 3, 2, 1, 1, 0 ]}
    TERNARY: { nradmax_by_orders: [ 15, 3, 3, 2, 1 ],    lmax_by_orders: [ 0, 2, 2, 1, 1 ], }
    ALL:     { nradmax_by_orders: [ 15, 3, 2, 1, 1 ],    lmax_by_orders: [ 0, 2, 2, 1, 1 ] }
data:
  filename: collected.pckl.gzip
fit:
  loss: { kappa: 0.05, L1_coeffs: 1e-8,  L2_coeffs: 1e-8}
  optimizer: BFGS
  maxiter: 1000
  repulsion: auto
  ladder_step: 200
  ladder_type: power_order
  min_relative_train_loss_per_iter: 5e-5
  min_relative_test_loss_per_iter: 1e-5
  early_stopping_patience: 200
backend:
  evaluator: tensorpot
  batch_size: 100
  display_step: 50
```

Run pacemaker:

```bash
pacemaker input.yaml
```

---

## 2. Active Learning for Potential Refinement

### 2.1 Active Set Generation

Generate an active subset of configurations using ACE extrapolation metrics:

```bash
pace_activeset -d fitting_data_info.pckl.gzip output_potential.yaml
```

This creates `output_potential.asi` (active set index file).

### 2.2 Exploration MD using LAMMPS

Run MD simulations to explore new configurations.

**Round 1 — Initial exploration (LAMMPS input):**

```lammps
log Ru.log
units metal
atom_style atomic
boundary p p p
read_data Ru.data
pair_style pace/extrapolation
pair_coeff * * output_potential.yaml output_potential.asi Ru
fix pace_gamma all pair 5 pace/extrapolation gamma 1
run 20000
```

**Round 2 — Biased sampling:**

```lammps
log Ru.log 
units metal 
atom_style atomic 
boundary p p p 
read_data Ru.data 
change_box all triclinic 
pair_style pace/extrapolation 
pair_coeff * * output_potential.yaml output_potential.asi Ru 
fix pace_gamma all pair 5 pace/extrapolation gamma 1 
compute max_pace_gamma all reduce max f_pace_gamma 
variable dump_skip equal "c_max_pace_gamma < 5" 
dump pace_dump all custom 20 extrapolative_structures.dump id type x y z f_pace_gamma 
dump_modify pace_dump skip v_dump_skip 
variable max_pace_gamma equal c_max_pace_gamma 
fix extreme_extrapolation all halt 10 v_max_pace_gamma > 20 
variable mvol equal vol 
variable mlx equal lx 
variable mly equal ly 
variable mlz equal lz 
variable mpress equal press 
velocity all create 100.0 3313 
fix f1 all npt temp 100.0 1000.0 0.1 iso 0.0 0.0 0.1 
thermo_style custom step pe press vol etotal temp lx ly lz 
thermo 10 
run 50000 
unfix f1 
fix f1 all npt temp 1000.0 1000.0 0.1 iso 0.0 0.0 0.1 
thermo_style custom step pe press vol etotal temp lx ly lz 
thermo 10 
run 50000
```

### 2.3 Prepare Exploration Set

**This step uses `myace` through the `collect-data` CLI.**

Convert candidate configurations into a dataset:

```bash
uv run collect-data extrapolative_structures.dump \
    --format lammps-dump \
    --lammps-map "1:Ru" \
    --output structures_to_eval.pckl.gzip
```

### 2.4 Evaluate & Select Configurations

**This step uses `myace` through the `ace-learn` CLI.**

Select the most uncertain configurations for DFT labeling:

```bash
uv run ace-learn current_potential.yaml structures_to_eval.pckl.gzip \
    --asi current_potential.asi \
    --select 20 \
    --gamma-threshold 5 \
    --output-selection-dir selected_for_dft
```

This produces `selected_for_dft/` containing `.xyz` files ready for DFT calculations.

### 2.5 Perform DFT Calculations

Run high-accuracy DFT calculations on the selected structures. Overwrite the `.xyz` files so that energy and forces are embedded directly.

### 2.6 Collect New Labeled Data

**This step uses `myace` again to fold the new DFT results back into the workflow.**

```bash
uv run collect-data selected_for_dft \
    --format extxyz \
    --ref-energies ref.json \
    --output new_labeled_data.pckl.gzip
```

### 2.7 Upfitting and Iterate

Merge new labeled data with the main training set and retrain the ACE potential. Repeat the active learning cycle until convergence (typically 3-5 iterations).

---

## 3. Free Energy Calculation via Non-Equilibrium Methods

### 3.1 Setup calphy

Using the final ACE potential with the `calphy` package:

**Input YAML for calphy:**

```yaml
calculations:
- element: Ru
  lattice: hcp
  mass: 101.1
  equilibration_control: nose-hoover
  md:
    timestep: 0.001
  mode: ts
  n_equilibration_steps: 10000
  n_switching_steps: 100000
  pair_style: pace
  pair_coeff: '* * ./potentials/Ru.yace Ru'
  repeat:
  - 18
  - 18
  - 18
  pressure: 0.0
  temperature:
  - 300.0
  - 2523.0
```

Run calphy:

```bash
calphy -i input.yaml
```

### 3.2 Heat Capacity Calculation

The Gibbs free energy is fitted using the polynomial form:

$$G = A + BT + CT\ln T + DT^2 + ET^3 + F/T$$

The heat capacity is obtained from:

$$C_p = -T \frac{d^2G}{dT^2}$$

---

## Summary

| Stage | Tool | Purpose |
|-------|------|---------|
| Structure sampling | VASP (on-the-fly MD) | Generate diverse configurations |
| Data extraction | gosh-adaptor + myace | Parse DFT outputs into DataFrames |
| Potential training | pacemaker | Fit ACE potential |
| Active set generation | pace_activeset | Create extrapolation index |
| Exploration MD | LAMMPS + PACE | Sample phase space |
| Candidate selection | myace (ace-learn) | Identify uncertain structures |
| DFT labeling | VASP | High-accuracy calculations |
| Free energy | calphy | Thermodynamic properties |

---

## Next Steps

- See [myace.md](myace.md) for detailed API documentation
- See [installation.md](installation.md) for setup instructions
