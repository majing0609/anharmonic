# src/myace/calculators.py

import os
import shutil
import subprocess
import numpy as np
from typing import List, Dict
import tempfile

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
from pyace import PyACECalculator
from calorine.calculators import CPUNEP

class NEPCalculator(CPUNEP):
    """
    An ASE-compliant calculator for Neuroevolution Potentials (NEP), serving as a
    wrapper for calorine's CPUNEP calculator to integrate it into the myace project.
    Generated code
    This wrapper makes NEP a first-class citizen within the myace ecosystem,
    allowing for future extensions or myace-specific customizations.

    Args:
        model_filename (str): Path to the NEP potential file (e.g., 'nep.txt').
        **kwargs: Additional keyword arguments passed to the CPUNEP constructor.
    """
    def __init__(self, model_filename: str, **kwargs):
        """Initializes the NEPCalculator."""
        super().__init__(model_filename=model_filename, **kwargs)
        

# default template for lasp.in file
DEFAULT_LASP_IN_TEMPLATE = """
potential NN
%block netinfo
{potentials_block}
%endblock netinfo
PrintChg 0
explore_type readarc
"""

class LaspCalculator(Calculator):
    """
    An ASE calculator for the LASP code.
    This version runs each calculation in an isolated temporary directory.
    """

    implemented_properties = ["energy", "forces", "stress"]
    command = "lasp"

    def __init__(
        self, potential_path: str, potentials: Dict[str, str] = None, **kwargs
    ):
        """
        Initializes the LaspCalculator.

        For convenience, it defaults to a standard Fe-C potential setup.

        Args:
            potentials (Dict[str, str], optional): Maps elements to potential files.
                                                   Defaults to {'Fe': 'FeCHO.pot', 'C': 'FeCHO.pot'}.
            potential_path (str): Directory where potential files are stored.
            **kwargs: Standard ASE Calculator arguments.
        """
        super().__init__(**kwargs)

        # The default is for FexCy
        if potentials is None:
            self.potentials = {"Fe": "FeCHO.pot", "C": "FeCHO.pot"}
        else:
            self.potentials = potentials

        self.potential_path = potential_path

        if not shutil.which(self.command):
            raise FileNotFoundError(
                f"Command '{self.command}' not found. Ensure LASP is in your PATH."
            )

    def calculate(
        self,
        atoms: Atoms = None,
        properties: List[str] = ["energy"],
        system_changes=all_changes,
    ):
        super().calculate(atoms, properties, system_changes)

        with tempfile.TemporaryDirectory(prefix="lasp-") as tmpdir:
            self.prepare_input_files(tmpdir)
            self.run_lasp(tmpdir)
            self.parse_and_set_results(tmpdir)

    def prepare_input_files(self, calc_dir: str):
        """Prepares lasp.in, lasp.str and copies potential files into calc_dir."""
        # a) Create lasp.in
        pot_block_str = "\n".join(
            [f"  {symbol}  {filename}" for symbol, filename in self.potentials.items()]
        )
        lasp_in_content = DEFAULT_LASP_IN_TEMPLATE.format(
            potentials_block=pot_block_str
        )
        with open(os.path.join(calc_dir, "lasp.in"), "w") as f:
            f.write(lasp_in_content)

        # b) Create lasp.str using a robust two-step process
        lasp_str_path = os.path.join(calc_dir, "lasp.str")
        write(lasp_str_path, self.atoms, format="dmol-arc")
        with open(lasp_str_path, "r") as f:
            content = f.read()
        with open(lasp_str_path, "w") as f:
            f.write(content.strip())

        # c) Copy potential files
        for pot_file in set(self.potentials.values()):
            src = os.path.join(self.potential_path, pot_file)
            if not os.path.exists(src):
                raise FileNotFoundError(
                    f"Potential file '{pot_file}' not found in '{self.potential_path}'"
                )
            shutil.copy(src, calc_dir)

    def run_lasp(self, calc_dir: str):
        """Executes the LASP command within calc_dir."""
        try:
            subprocess.run(
                self.command, shell=True, check=True, capture_output=True, text=True, cwd=calc_dir
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"LASP calculation failed in '{calc_dir}' with return code {e.returncode}.\n"
                f"Stderr:\n{e.stderr}"
            )

    def parse_and_set_results(self, calc_dir: str):
        """Parses allfor.arc from calc_dir and sets the results dictionary."""
        output_file = os.path.join(calc_dir, "allfor.arc")
        if not os.path.exists(output_file):
            raise FileNotFoundError(
                f"LASP output file '{output_file}' not found after execution."
            )

        with open(output_file, "r") as f:
            lines = f.readlines()

        self.results["energy"] = float(lines[0].split()[-1])
        self.results["stress"] = np.array([float(s) for s in lines[1].split()])
        force_lines = lines[2 : 2 + len(self.atoms)]
        self.results["forces"] = np.array(
            [[float(val) for val in line.split()] for line in force_lines]
        )


class DeltaCalculator(Calculator):
    """
    An ASE calculator that combines a low-cost baseline calculator with a
    machine-learned delta model (e.g., an ACE potential).

    The total properties are computed as: Prop_total = Prop_baseline + Prop_delta
    """
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, baseline_calculator: Calculator, delta_potential_file: str, **kwargs):
        """
        Initializes the DeltaCalculator.

        Args:
            baseline_calculator (Calculator): An initialized ASE calculator object for
                                              the low-cost baseline (e.g., LaspCalculator).
            delta_potential_file (str): Path to the trained potential file for the
                                        delta model (e.g., an ACE .yaml file).
        """
        super().__init__(**kwargs)
        if not isinstance(baseline_calculator, Calculator):
            raise TypeError("baseline_calculator must be an ASE Calculator instance.")
            
        self.baseline_calc = baseline_calculator
        self.delta_calc = PyACECalculator(delta_potential_file)

    def calculate(self, atoms: Atoms = None, properties: List[str] = None, system_changes=all_changes):
        """
        Calculates the requested properties by summing the baseline and delta results.
        """
        if properties is None:
            properties = self.implemented_properties

        # It's crucial to call the parent's calculate method first.
        # This handles state changes and ensures we don't recalculate unnecessarily.
        super().calculate(atoms, properties, system_changes)

        # 1. Get properties from the baseline calculator
        # We use self.atoms, which is set by super().calculate()
        base_results = self.baseline_calc.get_properties(self.atoms, properties)

        # 2. Get properties from the delta calculator
        delta_results = self.delta_calc.get_properties(self.atoms, properties)

        # 3. Sum the results and store them in self.results
        for prop in properties:
            # Handle cases where one of the calculators might not support a property
            val_base = base_results.get(prop)
            val_delta = delta_results.get(prop)

            if val_base is not None and val_delta is not None:
                self.results[prop] = val_base + val_delta
            elif val_base is not None:
                self.results[prop] = val_base
            elif val_delta is not None:
                self.results[prop] = val_delta
