# src/myace/utils.py
"""
This module contains general-purpose utility functions that can be reused
across different parts of the myace workflow, particularly for analysis.
"""
import logging
from typing import Optional, Union, Tuple, Dict
from tqdm.auto import tqdm
from collections import Counter

import numpy as np
import pandas as pd
from ase import Atoms
from ase.optimize import FIRE, BFGS
from ase import units
from ase.constraints import ExpCellFilter
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.md import MDLogger
from ase.calculators.calculator import Calculator


def get_max_force_component(forces: np.ndarray) -> float:
    """
    Calculates the maximum absolute force component for a given ASE Atoms object.
    """
    return np.max(np.abs(forces))


def get_max_force_norm(forces: np.ndarray) -> float:
    """
    Calculates the maximum force norm from an array of force vectors.
    """
    # Calculate the L2 norm (Euclidean distance) for each force vector (axis=1)
    # and then find the maximum value in the resulting 1D array of norms.
    return np.linalg.norm(forces, axis=1).max()


def generate_ev_structures(
    initial_structure: Atoms,
    scale_min: float = 0.95,
    scale_max: float = 1.05,
    n_points: int = 11
    ) -> pd.DataFrame:
    """
    Generates a series of isotropically scaled structures for E-V curve calculation
    using a simplified and more convenient interface.
    Generated code
    Args:
        initial_structure (Atoms): The starting (presumably equilibrium) structure.
        scale_min (float): The minimum scaling factor (e.g., 0.95 for 5% compression).
        scale_max (float): The maximum scaling factor (e.g., 1.05 for 5% expansion).
        n_points (int): The total number of structures to generate, including the endpoints.

    Returns:
        pd.DataFrame: A DataFrame with 'name' and 'ase_atoms' columns for the new structures.
    """
    records = []
    original_cell = initial_structure.get_cell()
    scale_factors = np.linspace(scale_min, scale_max, n_points)

    for scale in scale_factors:
        strained_atoms = initial_structure.copy()
        strained_atoms.set_cell(original_cell * scale, scale_atoms=True)

        # Create a descriptive name for each structure, including volume for easy reference
        volume = strained_atoms.get_volume()
        name = f"ev_scale_{scale:.4f}_vol_{volume:.2f}"

        records.append({
            'name': name,
            'ase_atoms': strained_atoms
        })

    logging.info(f"Generated {len(records)} structures with scaling from {min(scale_factors):.4f} to {max(scale_factors):.4f}")
    return pd.DataFrame(records)


def sample_by_energy(
    df: pd.DataFrame,
    frac: float = 0.4,
    energy_col: str = 'energy',
    energy_scale: float = 0.1,
    baseline_frac: float = 0.01,
    random_state: Optional[int] = None
) -> pd.DataFrame:
    """
    Performs weighted random sampling based on energy, with a baseline weight
    to ensure all configurations have a chance of being selected.

    This version uses a linear weighting scheme plus a baseline to avoid
    the issue of low-energy states having near-zero selection probability.

    Args:
        df (pd.DataFrame): The input DataFrame.
        frac (float): The fraction of items to return. Defaults to 0.4.
        energy_col (str, optional): The energy column for weighting. Defaults to 'energy'.
        energy_scale (float, optional): (Currently unused but preserved for API consistency).
        baseline_frac (float, optional): A baseline weight given to all samples,
                                         expressed as a fraction of the maximum
                                         energy-dependent weight. This ensures low-energy
                                         structures have a non-zero chance of selection.
                                         Defaults to 0.01 (1%).
        random_state (Optional[int], optional): Seed for reproducibility.

    Returns:
        pd.DataFrame: A new DataFrame with the energy-weighted sample.
    """
    assert not df.empty

    if not 0 < frac <= 1:
        raise ValueError("The 'frac' parameter must be between 0 and 1.")
    if energy_col not in df.columns:
        raise ValueError(f"The specified energy column '{energy_col}' does not exist in the DataFrame.")

    num_samples_to_select = int(len(df) * frac)

    if num_samples_to_select == 0 and len(df) > 0:
        logging.info(f"Group size ({len(df)}) is too small for frac={frac}. Selecting 1 sample instead.")
        num_samples_to_select = 1

    if num_samples_to_select == 0:
         return pd.DataFrame()

    energies = df[energy_col]

    # 1. Calculate the energy-dependent part (linear ramp)
    energy_dependent_weights = energies - energies.min()

    # 2. Determine the baseline weight
    max_energy_weight = energy_dependent_weights.max()
    # Handle the edge case where all energies are identical
    if max_energy_weight == 0:
        # In this case, all weights will be equal, resulting in uniform sampling.
        baseline_weight = 1.0
    else:
        baseline_weight = max_energy_weight * baseline_frac

    # 3. Combine them to get the final weights
    final_weights = baseline_weight + energy_dependent_weights

    sampled_df = df.sample(
        n=num_samples_to_select,
        weights=final_weights,
        replace=False,
        random_state=random_state
    )

    return sampled_df.sort_index()


class Mushybox(Atoms):
    """
    A wrapper for an Atoms object that allows for simultaneous optimization
    of atomic positions and cell vectors by presenting them as a single
    entity to an ASE optimizer, providing more explicit control over the process.
    Inspired by user-provided code for robust cell relaxation.
    """
    def __init__(self, atoms_instance: Atoms, express=np.zeros((3, 3)), fixstrain=np.ones((3, 3))):
        self.atoms_instance = atoms_instance
        self.express = express * units.GPa
        self.fixstrain = fixstrain
        vol = self.atoms_instance.get_volume()
        natoms = len(self.atoms_instance)
        avglen = (vol / natoms) ** (1.0 / 3.0)
        self.jacobian = avglen * natoms**0.5
        super().__init__(atoms_instance)

    def get_positions(self):
        # We present a flattened array of DoFs to the optimizer,
        # but the optimizer interacts via get_forces and set_positions.
        # Returning zeros is a standard trick in such wrappers.
        return np.zeros((len(self), 3))

    def set_positions(self, new_positions):
        atom_displacements = new_positions[:-3]
        cell_displacements = new_positions[-3:]

        # Update atom positions
        current_atom_pos = self.atoms_instance.get_positions()
        self.atoms_instance.set_positions(current_atom_pos + atom_displacements)

        # Update cell vectors based on "displacements" of the 3 cell vectors
        current_cell = self.atoms_instance.get_cell()
        dcell = np.dot(current_cell, cell_displacements) / self.jacobian
        self.atoms_instance.set_cell(current_cell + dcell, scale_atoms=True)

    def get_forces(self, apply_constraint=True):
        # Standard atomic forces
        atom_forces = self.atoms_instance.get_forces(apply_constraint=apply_constraint)

        # "Forces" on the cell vectors derived from stress
        stress_tensor = self.atoms_instance.get_stress(voigt=False) # Get 3x3 stress tensor
        vol = self.atoms_instance.get_volume()

        # Force on cell is -V * (stress - external_pressure), constrained by fixstrain
        cell_forces_tensor = -vol * (stress_tensor - self.express)
        cell_forces_tensor *= self.fixstrain

        # Project the force tensor onto the lattice vectors
        cell_forces = np.dot(cell_forces_tensor, np.linalg.inv(self.atoms_instance.get_cell())).T
        cell_forces /= self.jacobian

        return np.vstack((atom_forces, cell_forces))

    def get_potential_energy(self, force_consistent=False):
        return self.atoms_instance.get_potential_energy(force_consistent=force_consistent)

    def __len__(self):
        return len(self.atoms_instance) + 3


# 2025-07-27: as in calorine
from ase.filters import FrechetCellFilter
def relax_structure_frechet(
    atoms: Atoms,
    fmax: float = 0.05,
    steps: int = 200,
    optimize_cell: bool = True,
    logfile: str = '-',
    observer: Optional[callable] = None
) -> int:
    """
    Performs geometry optimization using FIRE, with cell relaxation handled by
    ASE's standard FrechetCellFilter.

    This function is a direct counterpart to the Mushybox-based relax_structure,
    allowing for a side-by-side comparison of the two cell optimization strategies.
    It modifies the input 'atoms' object in-place.

    Args:
        atoms (Atoms): The ASE Atoms object to relax, with a calculator attached.
        fmax (float): Max force criteria for convergence (eV/Å).
        steps (int): Max optimization steps.
        optimize_cell (bool): If True, use FrechetCellFilter to optimize both atoms and cell.
        logfile (str): Path to a log file. Use '-' for stdout.
        observer (Optional[callable]): An ASE optimizer observer function.

    Returns:
        int: The total number of optimization steps performed.
    """
    if atoms.calc is None:
        raise ValueError("A calculator must be attached to the Atoms object before relaxation.")

    # --- 核心逻辑替换 ---
    # Instead of Mushybox, we use the standard ASE FrechetCellFilter.
    # The filter wraps the atoms object, presenting both atomic and cell
    # degrees of freedom to the optimizer.
    if optimize_cell:
        optimizer_obj = FrechetCellFilter(atoms)
    else:
        optimizer_obj = atoms
    # --------------------

    dyn = BFGS(optimizer_obj, logfile=logfile)

    if observer:
        dyn.attach(observer)

    try:
        dyn.run(fmax=fmax, steps=steps)
    except StopIteration as e:
        logging.warning(f"Relaxation stopped by observer: {e}")
    except RuntimeError as e:
        if "StopIteration" not in str(e):
            raise
        logging.warning(f"Relaxation stopped by observer (caught as RuntimeError).")
    return dyn.get_number_of_steps()


def relax_structure(
    atoms: Atoms,
    fmax: float = 0.05,
    steps: int = 200,
    optimize_cell: bool = True,
    logfile: str = '-',
    observer: Optional[callable] = None
) -> int:
    """
    Performs a standard geometry optimization using the FIRE algorithm.

    Note: This function modifies the input 'atoms' object in-place, which
    will represent the final state of the structure after optimization.

    Args:
        atoms (Atoms): The ASE Atoms object to relax, with a calculator attached.
        fmax (float): Max force criteria for convergence (eV/Å).
        steps (int): Max optimization steps.
        optimize_cell (bool): If True, optimize both atoms and cell.
        logfile (str): Path to a log file. Use '-' for stdout.
        observer (Optional[callable]): A function to be called at each step,
                                       adhering to the ASE optimizer's observer pattern.

    Returns:
        int: The total number of optimization steps performed.
    """
    if atoms.calc is None:
        raise ValueError("A calculator must be attached to the Atoms object before relaxation.")

    optimizer_obj = Mushybox(atoms) if optimize_cell else atoms
    dyn = FIRE(optimizer_obj, logfile=logfile)

    if observer:
        dyn.attach(observer)

    try:
        # dyn.run() will stop if the observer raises StopIteration
        dyn.run(fmax=fmax, steps=steps)
    except StopIteration as e:
        # This handles the case where the signal is caught directly
        logging.warning(f"Relaxation stopped by observer: {e}")
    except RuntimeError as e:
        # This handles the modern Python case where StopIteration is wrapped
        if "StopIteration" not in str(e):
            raise  # Re-raise if it's a different, unexpected RuntimeError
        logging.warning(f"Relaxation stopped by observer (caught as RuntimeError).")

    return dyn.get_number_of_steps()


def run_md(
    atoms: Atoms,
    temperature_K: float,
    total_steps: int,
    timestep_fs: float = 2.0,
    pressure_GPa: Optional[float] = None,
    trajectory_interval: int = 100,
    logfile: str = '-'
) -> pd.DataFrame:
    """
    Runs a simple NVT or NPT molecular dynamics simulation to generate a trajectory.

    Args:
        atoms (Atoms): The starting Atoms object with a calculator attached.
        temperature_K (float): Target temperature in Kelvin.
        total_steps (int): Total number of MD steps to run.
        timestep_fs (float): Timestep in femtoseconds.
        pressure_GPa (Optional[float]): If provided, runs NPT at this pressure.
                                        If None, runs NVT.
        trajectory_interval (int): How often to save a frame to the trajectory.
        logfile (str): Path to a log file. Use '-' for stdout.

    Returns:
        pd.DataFrame: A DataFrame containing the collected trajectory.
    """
    if atoms.calc is None:
        raise ValueError("A calculator must be attached to the Atoms object before running MD.")

    # Set initial temperature
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, force_temp=True)

    dyn_atoms = atoms
    if pressure_GPa is not None:
        print(f"--- Starting NPT MD at {temperature_K} K and {pressure_GPa} GPa ---")
        # For NPT, we couple the cell to the thermostat/barostat
        # dyn_atoms = ExpCellFilter(atoms, hydrostatic_strain=True, constant_volume=False)
        dyn_atoms = Mushybox(atoms)
        # Langevin expects pressure in ASE units (eV/Å^3)
        pressure_ase = pressure_GPa * units.GPa
        dyn = Langevin(dyn_atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_K,
                       friction=0.02, external_stress=pressure_ase)
    else:
        print(f"--- Starting NVT MD at {temperature_K} K ---")
        dyn = Langevin(dyn_atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_K,
                       friction=0.02)

    trajectory_records = []

    def observer():
        """Observer to collect trajectory data at specified intervals."""
        step = dyn.get_number_of_steps()
        if step % trajectory_interval == 0:
            energy = atoms.get_potential_energy(force_consistent=True)
            k = atoms.get_kinetic_energy() / (1.5 * units.kB * len(atoms))
            current_atoms = atoms.copy() # Always copy the base atoms object
            current_atoms.calc = None # For pickle-friendly DataFrame
            record = {
                'name': f"md_step_{step}",
                'ase_atoms': current_atoms,
                'energy': energy,
                'temperature_K': k,
            }
            trajectory_records.append(record)

    dyn.attach(observer)

    # Also attach a standard MD logger
    dyn.attach(MDLogger(dyn, atoms, logfile, header=True, stress=False), interval=trajectory_interval)

    dyn.run(total_steps)

    print("--- MD Finished ---")
    return pd.DataFrame(trajectory_records)


def create_delta_dataset(
    ground_truth_df: pd.DataFrame,
    baseline_calculator: Calculator,
    truth_ref_energies: Dict[str, float],
    baseline_ref_energies: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Creates a robust delta learning dataset by subtracting the binding energies
    of a baseline model from a high-accuracy ground truth model.

    The target property for the new ML model becomes:
    E_target = E_corrected_truth - E_corrected_baseline
    F_target = F_truth - F_baseline

    This ensures that the delta model is trained on the difference in binding
    energies, which is the correct approach for `pacemaker`.

    Args:
        ground_truth_df (pd.DataFrame): DataFrame with 'ase_atoms', 'energy', 'forces'
                                        from the high-accuracy source (e.g., DFT).
        baseline_calculator (Calculator): Initialized ASE calculator for the baseline model.
        truth_ref_energies (Dict[str, float]): Reference energies for the ground truth model.
        baseline_ref_energies (Optional[Dict[str, float]]): Reference energies for the
                                                             baseline model. Defaults to zero
                                                             for all elements, which is common
                                                             for classical potentials.

    Returns:
        pd.DataFrame: A new DataFrame ready for training a delta model, with target
                      properties in the 'energy_corrected' and 'forces' columns.
    """
    if baseline_ref_energies is None:
        baseline_ref_energies = {}

    delta_records = []
    logging.info(f"Starting Delta calculation for {len(ground_truth_df)} structures...")

    for index, row in tqdm(ground_truth_df.iterrows(), total=len(ground_truth_df), desc="Creating Delta Dataset"):
        atoms = row["ase_atoms"].copy()

        energy_truth = row.get("energy")
        forces_truth = row.get("forces")

        if energy_truth is None or forces_truth is None:
            logging.warning(f"Skipping structure {row.get('name', index)} due to missing ground truth data.")
            continue

        # Helper to calculate binding energy
        def get_binding_energy(atoms_obj, total_energy, ref_energies):
            counts = Counter(atoms_obj.get_chemical_symbols())
            ref_energy = sum(counts[el] * ref_energies.get(el, 0) for el in counts)
            return total_energy - ref_energy

        # Calculate binding energy for the ground truth data
        energy_corrected_truth = get_binding_energy(atoms, energy_truth, truth_ref_energies)

        # Calculate properties and binding energy for the baseline model
        atoms.calc = baseline_calculator
        try:
            energy_base = atoms.get_potential_energy()
            forces_base = atoms.get_forces()
            energy_corrected_base = get_binding_energy(atoms, energy_base, baseline_ref_energies)

            # --- Calculate the final delta targets ---
            target_energy_corrected = energy_corrected_truth - energy_corrected_base
            target_forces = forces_truth - forces_base

            # Create a clean atoms object for storage, removing the calculator
            atoms_for_storage = atoms.copy()
            atoms_for_storage.calc = None

            # Append the record, formatted for pacemaker
            delta_records.append({
                "name": row.get("name", f"structure_{index}"),
                "ase_atoms": atoms_for_storage,
                "energy_corrected": target_energy_corrected,
                "forces": target_forces,
            })
        except Exception as e:
            logging.warning(f"Skipping structure {row.get('name', index)} due to calculator error: {e}")

    logging.info("Delta calculation complete.")
    return pd.DataFrame(delta_records)

def generate_evaluated_dataset(df: pd.DataFrame, calculator: "Calculator") -> pd.DataFrame:
    """
    Generates model predictions for a given dataset using a provided ASE calculator
    and returns a standardized DataFrame.

    This function serves as a universal prediction generator, creating a common
    data interface for various downstream analysis tools. It is a general-purpose
    model validation utility that is decoupled from any specific calculator implementation.

    Args:
        df (pd.DataFrame): Input DataFrame containing ground truth data,
                           must include an 'ase_atoms' column.
        calculator (Calculator): An initialized ASE-compliant calculator instance.

    Returns:
        pd.DataFrame: A new DataFrame with standardized columns for ground truth
                      ('energy_corrected', 'forces') and predictions ('energy_pred',
                      'forces_pred'), suitable for use with `plotting` tools.
    """
    if 'ase_atoms' not in df.columns:
        raise ValueError("Input DataFrame must contain 'ase_atoms' column.")
    if not isinstance(calculator, Calculator):
        raise TypeError("The 'calculator' argument must be an ASE Calculator instance.")

    prediction_records = []
    calculator_name = calculator.__class__.__name__
    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Predicting with {calculator_name}"):
        atoms = row['ase_atoms'].copy()
        atoms.calc = calculator

        # Run prediction
        pred_energy = atoms.get_potential_energy()
        pred_forces = atoms.get_forces()

        # Run prediction for stress as well
        pred_stress = atoms.get_stress(voigt=True)

        # Build the record with standardized column names
        record = {
            'name': row.get('name'),
            'ase_atoms': atoms,
            'NUMBER_OF_ATOMS': len(atoms),
            # Ground truth columns (for downstream analysis)
            'energy': row.get('energy'),
            'energy_corrected': row.get('energy_corrected'),
            'energy_corrected_per_atom': row.get('energy_corrected_per_atom'),
            'forces': row.get('forces'),
            'stress': row.get('stress'),
            # Prediction columns with standard names
            'energy_pred': pred_energy,
            'forces_pred': pred_forces,
            'stress_pred': pred_stress,
        }
        prediction_records.append(record)

    return pd.DataFrame(prediction_records)
