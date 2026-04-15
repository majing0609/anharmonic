# src/myace/active_learning.py
"""
This module contains core, reusable logic for active learning workflows,
including structure evaluation and D-optimal selection.
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Optional
import logging

# --- pyace Core Imports ---
from pyace import PyACECalculator, BBasisConfiguration
from pyace.aceselect import select_structures_maxvol
from pyace.activelearning import load_active_inverse_set, compute_A_active_inverse

# --- Local Project Imports ---
from .io import load_ace_calculator

# Configure logging if not already configured by a higher-level script
# This is a basic configuration.
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt="%Y-%m-%d %H:%M:%S")


def evaluate_configs_in_dataframe(df: pd.DataFrame, calc: PyACECalculator) -> pd.DataFrame:
    """
    Evaluates all configurations in a DataFrame using the given ACE calculator.

    This function adds several evaluation columns. If these columns already
    exist in the input DataFrame, they are dropped and re-calculated.

    Args:
        df (pd.DataFrame): DataFrame containing an 'ase_atoms' column.
        calc (PyACECalculator): The ACE calculator to use for evaluation.

    Returns:
        pd.DataFrame: The DataFrame with added/updated evaluation columns.
    """
    if 'ase_atoms' not in df.columns:
        raise ValueError("Input DataFrame must contain an 'ase_atoms' column.")

    # --- BUG FIX: Drop existing evaluation columns to prevent duplication ---
    eval_cols_to_be_generated = [
        'ace_energy', 'ace_forces', 'max_gamma', 'dft_energy',
        'max_dft_force_norm', 'max_ace_force_norm', 'total_energy_error',
        'max_delta_force_norm', 'energy_error_per_atom', 'forces_rmse'
    ]

    existing_cols = [col for col in eval_cols_to_be_generated if col in df.columns]

    df_clean = df
    if existing_cols:
        logging.info(f"Input data already contains evaluation columns: {existing_cols}. They will be dropped and re-calculated.")
        df_clean = df.drop(columns=existing_cols)
    # --------------------------------------------------------------------

    results = []
    # Use the cleaned DataFrame for iteration
    for index, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc="Evaluating Configurations"):
        atoms = row['ase_atoms'].copy()
        atoms.calc = calc

        res = {}
        # Core ACE calculations
        res['ace_energy'] = atoms.get_potential_energy()
        ace_forces_raw = atoms.get_forces()
        res['ace_forces'] = ace_forces_raw

        gamma_values = calc.results.get("gamma")
        res['max_gamma'] = np.max(gamma_values) if gamma_values is not None and gamma_values.size > 0 else np.nan

        # DFT reference data
        dft_energy = row.get('energy')
        dft_corrected_energy = row.get('energy_corrected')
        dft_forces_raw = row.get('forces')
        res['dft_energy'] = dft_energy

        # --- Corrected Error and Force Metric Calculations ---

        res['max_dft_force_norm'] = np.nan
        if dft_forces_raw is not None:
            try:
                norms = np.linalg.norm(dft_forces_raw, axis=1)
                if norms.size > 0:
                    res['max_dft_force_norm'] = np.max(norms)
            except Exception as e:
                logging.debug(f"Row {index}: Could not calculate max_dft_force_norm. Error: {e}")

        res['max_ace_force_norm'] = np.nan
        if ace_forces_raw is not None:
            try:
                norms = np.linalg.norm(ace_forces_raw, axis=1)
                if norms.size > 0:
                    res['max_ace_force_norm'] = np.max(norms)
            except Exception as e:
                logging.debug(f"Row {index}: Could not calculate max_ace_force_norm. Error: {e}")

        energy_to_compare = dft_corrected_energy if dft_corrected_energy is not None else dft_energy

        res['total_energy_error'] = np.nan
        if energy_to_compare is not None and res['ace_energy'] is not None:
            res['total_energy_error'] = res['ace_energy'] - energy_to_compare

        res['max_delta_force_norm'] = np.nan
        if dft_forces_raw is not None and ace_forces_raw is not None and getattr(dft_forces_raw, 'shape', None) == getattr(ace_forces_raw, 'shape', None):
            try:
                delta_forces = ace_forces_raw - dft_forces_raw
                norms = np.linalg.norm(delta_forces, axis=1)
                if norms.size > 0:
                    res['max_delta_force_norm'] = np.max(norms)
            except Exception as e:
                logging.debug(f"Row {index}: Could not calculate max_delta_force_norm. Error: {e}")

        res['energy_error_per_atom'] = np.nan
        num_atoms = len(atoms)
        if energy_to_compare is not None and res['ace_energy'] is not None and num_atoms > 0:
            res['energy_error_per_atom'] = (res['ace_energy'] - energy_to_compare) / num_atoms

        res['forces_rmse'] = np.nan
        if dft_forces_raw is not None and ace_forces_raw is not None and getattr(dft_forces_raw, 'shape', None) == getattr(ace_forces_raw, 'shape', None):
            try:
                res['forces_rmse'] = np.sqrt(np.mean((ace_forces_raw - dft_forces_raw)**2))
            except Exception as e:
                logging.debug(f"Row {index}: Could not calculate forces_rmse. Error: {e}")

        results.append(res)

    eval_df = pd.DataFrame(results, index=df_clean.index)
    # Use the cleaned DataFrame for concatenation
    return pd.concat([df_clean, eval_df], axis=1)


def select_d_optimal_candidates(
    candidate_df: pd.DataFrame,
    potential_file: str,
    max_to_select: int,
    active_set_file: Optional[str] = None,
    gamma_tolerance=1.01,
) -> pd.DataFrame:
    """
    Selects a D-optimal subset from a DataFrame of candidate structures.

    Note: This function assumes the input `candidate_df` already contains
    the necessary 'ase_atoms' column.

    Args:
        candidate_df (pd.DataFrame): DataFrame of candidates.
        potential_file (str): Path to the .yaml potential file.
        max_to_select (int): The maximum number of structures to select.
        active_set_file (Optional[str]): Path to an existing .asi file for baseline.

    Returns:
        pd.DataFrame: A DataFrame containing the selected optimal subset.
    """
    if 'ase_atoms' not in candidate_df.columns:
        raise ValueError("Input DataFrame for selection must contain an 'ase_atoms' column.")

    extra_projs = None
    if active_set_file and os.path.exists(active_set_file):
        asi = load_active_inverse_set(active_set_file)
        extra_projs = compute_A_active_inverse(asi)

    bconf = BBasisConfiguration(potential_file)

    df_selected = select_structures_maxvol(
        df=candidate_df,
        bconf=bconf,
        extra_A0_projections_dict=extra_projs,
        max_structures=max_to_select,
        gamma_tolerance= gamma_tolerance,
    )

    return df_selected


def evaluate_and_select(
    df: pd.DataFrame,
    potential_file: str,
    asi_file: Optional[str] = None,
    select_n: int = 0,
    gamma_threshold: float = 5.0,
    gamma_tolerance: float = 1.01,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    High-level API to evaluate a DataFrame of configurations and optionally
    select a high-uncertainty subset.

    Args:
        df (pd.DataFrame): The input DataFrame with an 'ase_atoms' column.
        potential_file (str): Path to the ACE potential .yaml file.
        asi_file (Optional[str], optional): Path to the .asi file for gamma calculations.
        select_n (int, optional): The number of candidates to select. If 0, no selection is performed.
        gamma_threshold (float, optional): The gamma value threshold for defining high-uncertainty.

    Returns:
        tuple[pd.DataFrame, Optional[pd.DataFrame]]:
            - The DataFrame with all evaluation results.
            - The DataFrame with only the selected candidates, or None if no selection was performed.
    """
    calculator = load_ace_calculator(potential_file, asi_file)
    evaluated_df = evaluate_configs_in_dataframe(df, calculator)

    selected_df = None
    if select_n > 0:
        if not asi_file:
             logging.warning("An 'asi_file' is typically required for meaningful D-optimal selection based on gamma. Proceeding without it may not yield optimal results if gamma is implicitly used by selection logic.")

        logging.info(f"\nPerforming D-optimal selection for {select_n} candidates...")

        candidate_pool_df = evaluated_df.copy()
        if asi_file and 'max_gamma' in evaluated_df.columns and not evaluated_df['max_gamma'].isnull().all():
            gamma_filtered_pool = evaluated_df[evaluated_df['max_gamma'] > gamma_threshold].copy()
            if not gamma_filtered_pool.empty:
                candidate_pool_df = gamma_filtered_pool
            else:
                logging.warning(f"No structures found above gamma threshold > {gamma_threshold}. D-optimal selection will proceed on all structures if any.")
        elif asi_file:
             logging.warning("asi_file provided, but 'max_gamma' column is not available or all NaN. D-optimal selection will proceed on all input structures.")
        else:
            logging.warning("No asi_file provided for gamma calculation. D-optimal selection will proceed on all input. Consider providing --asi for gamma-based pre-filtering.")


        if candidate_pool_df.empty:
            logging.warning(f"Candidate pool for D-optimal selection is empty. No selection performed.")
            selected_df = pd.DataFrame()
        elif len(candidate_pool_df) < select_n:
            logging.warning(f"Candidate pool size ({len(candidate_pool_df)}) is less than requested N ({select_n}). Selecting all from pool.")
            selected_df = select_d_optimal_candidates(
                candidate_df=candidate_pool_df,
                potential_file=potential_file,
                max_to_select=len(candidate_pool_df),
                active_set_file=asi_file,
                gamma_tolerance=gamma_tolerance,
            )
        else:
            selected_df = select_d_optimal_candidates(
                candidate_df=candidate_pool_df,
                potential_file=potential_file,
                max_to_select=select_n,
                gamma_tolerance=gamma_tolerance,
                active_set_file=asi_file
            )

    return evaluated_df, selected_df

from .utils import relax_structure, Mushybox, get_max_force_norm
from ase.optimize import FIRE
from ase import Atoms

def explore_with_ace_relaxation(
    atoms: Atoms,
    calculator: PyACECalculator,
    fmax: float = 0.1,
    steps: int = 50,
    optimize_cell: bool = True,
    extrapol_gamma_threshold: float = 1.01,
    terminate_gamma_threshold: Optional[float] = 20.0
) -> pd.DataFrame:
    """
    Uses an ACE potential to explore the energy landscape via relaxation,
    specifically to collect structures with high uncertainty (extrapolation grade).

    This function acts as a specialized workflow that leverages the generic
    `utils.relax_structure` by injecting an ACE-aware observer.

    Args:
        atoms (Atoms): The initial structure to explore.
        calculator (PyACECalculator): The ACE calculator to use.
        fmax (float): Max force criteria for convergence.
        steps (int): Max optimization steps.
        optimize_cell (bool): If True, optimize both atoms and cell.
        extrapol_gamma_threshold (float): The gamma value above which a structure
                                          is collected.
        terminate_gamma_threshold (Optional[float]): If set, the relaxation will
            be stopped immediately if max_gamma exceeds this value.

    Returns:
        pd.DataFrame: A DataFrame containing the collected high-uncertainty
                      structures, ready for D-optimal selection.
    """
    extrapolated_records = []

    def ace_observer():
        gamma_values = getattr(atoms.calc, 'results', {}).get("gamma")
        if gamma_values is None or gamma_values.size == 0:
            return

        max_g = np.max(gamma_values)

        if max_g > extrapol_gamma_threshold:
            step_index = len(extrapolated_records)
            current_atoms = atoms.copy()
            current_atoms.calc = None

            # Store the per-atom gamma values directly in the Atoms object
            # This is the standard ASE way and works well with extxyz format.
            if gamma_values is not None:
                current_atoms.set_array("gamma", gamma_values)

            record = {
                'name': f"explore_g{max_g:.2f}_s{step_index}",
                'ase_atoms': current_atoms,
                'energy': atoms.get_potential_energy(force_consistent=True),
                'max_force_norm': get_max_force_norm(atoms.get_forces()),
                'max_gamma': max_g
            }
            extrapolated_records.append(record)

        if terminate_gamma_threshold and max_g > terminate_gamma_threshold:
            raise StopIteration(f"Gamma ({max_g:.2f}) exceeded termination threshold.")

    original_calc = atoms.calc
    atoms.calc = calculator
    try:
        relax_structure(
            atoms,
            fmax=fmax,
            steps=steps,
            optimize_cell=optimize_cell,
            observer=ace_observer,
            logfile=None
        )
    finally:
        atoms.calc = original_calc

    return pd.DataFrame(extrapolated_records)
