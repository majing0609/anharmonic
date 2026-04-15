"""Active set utilities supporting NEP and ACE backends."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .. import io as mio

# -- NEP imports (lazy fallback in tests) --
try:  # pragma: no cover - optional dependency
    from calorine.nep.active_set import (
        gamma_scores as _nep_gamma_scores,
        select_active_set as _nep_select_active_set,
    )
    from calorine.nep.asi import load_asi as _nep_load_asi, save_asi as _nep_save_asi
except ImportError:  # pragma: no cover
    _nep_gamma_scores = None
    _nep_select_active_set = None
    _nep_load_asi = None
    _nep_save_asi = None

NEP_DEFAULTS: Dict[str, Any] = {
    "projection_batch_size": 64,
    "batch_size": 10000,
    "gamma_tol": 1.001,
    "maxvol_iter": 1000,
    "n_refinement": 10,
    "show_progress": False,
    "gamma_threshold": None,
    "max_to_select": None,
}

ACE_DEFAULTS: Dict[str, Any] = {
    "gamma_tol": 5.0,
    "batch_size": None,
    "n_batches": 4,
    "maxvol_iters": 300,
    "maxvol_refinement": 2,
    "verbose": False,
    "batch_size_option": "auto",
    "gamma_threshold": None,
    "max_to_select": None,
    "max_structures": -1,
}


@dataclass
class ActiveState:
    """Container capturing an active set snapshot."""

    df: pd.DataFrame
    asi: Dict[Any, np.ndarray]
    model_path: Path
    backend: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def require_backend(self, backend: str) -> None:
        if self.backend != backend:
            raise ValueError(
                f"State backend '{self.backend}' does not match requested '{backend}'."
            )


def _ensure_ase_atoms(df: pd.DataFrame) -> None:
    if "ase_atoms" not in df.columns:
        raise ValueError("Input DataFrame must contain an 'ase_atoms' column.")


def _resolve_backend(backend: Optional[str]) -> str:
    if backend is None:
        raise ValueError("Backend must be specified ('nep' or 'ace').")
    backend = backend.lower()
    if backend not in {"nep", "ace"}:
        raise ValueError(f"Unsupported backend '{backend}'.")
    return backend


def _merge_config(defaults: Dict[str, Any], config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = defaults.copy()
    if config:
        merged.update({k: v for k, v in config.items() if v is not None})
    return merged


def _build_nep_state(df: pd.DataFrame, model_path: Path, config: Dict[str, Any]) -> ActiveState:
    if _nep_select_active_set is None:
        raise ImportError("calorine is required for NEP active set operations.")

    structures: Sequence[Any] = df["ase_atoms"].tolist()
    if not structures:
        raise ValueError("Active set cannot be built from an empty DataFrame.")

    inverse_dict, indices = _nep_select_active_set(
        structures,
        str(model_path),
        batch_size=config.get("batch_size"),
        projection_batch_size=config.get("projection_batch_size"),
        gamma_tol=config.get("gamma_tol"),
        maxvol_iter=config.get("maxvol_iter"),
        n_refinement=config.get("n_refinement"),
        show_progress=config.get("show_progress", False),
        write_asi=False,
    )
    selected_df = df.iloc[indices].copy()
    meta = {
        "config": config,
        "selected_indices": list(indices),
        "elements": sorted(inverse_dict.keys()),
        "gamma_tol": float(config.get("gamma_tol")),
    }
    return ActiveState(selected_df, inverse_dict, model_path, "nep", meta)


def _import_pyace_components():  # pragma: no cover - heavy dependency
    from pyace import BBasisConfiguration
    from pyace.aceselect import (
        ACEBBasisSet,
        compute_active_set_by_batches,
        select_structures_maxvol,
    )
    from pyace.activelearning import load_active_inverse_set, save_active_inverse_set
    from myace.io import load_ace_calculator

    return {
        "BBasisConfiguration": BBasisConfiguration,
        "ACEBBasisSet": ACEBBasisSet,
        "compute_active_set_by_batches": compute_active_set_by_batches,
        "select_structures_maxvol": select_structures_maxvol,
        "load_active_inverse_set": load_active_inverse_set,
        "save_active_inverse_set": save_active_inverse_set,
        "load_ace_calculator": load_ace_calculator,
    }


def _build_ace_state(df: pd.DataFrame, model_path: Path, config: Dict[str, Any]) -> ActiveState:
    components = _import_pyace_components()
    BBasisConfiguration = components["BBasisConfiguration"]
    ACEBBasisSet = components["ACEBBasisSet"]
    compute_active_set_by_batches = components["compute_active_set_by_batches"]

    structures: Sequence[Any] = df["ase_atoms"].tolist()
    if not structures:
        raise ValueError("Active set cannot be built from an empty DataFrame.")

    bconf = BBasisConfiguration(str(model_path))
    bbasis = ACEBBasisSet(bconf)
    elements = list(bbasis.elements_name)

    batch_size = config.get("batch_size")
    n_batches = config.get("n_batches")
    if batch_size:
        n_batches = max(1, math.ceil(len(structures) / int(batch_size)))
    if not n_batches:
        n_batches = 1

    indices_array = np.arange(len(structures), dtype=int)

    result = compute_active_set_by_batches(
        bconf,
        structures,
        structure_ind_list=indices_array,
        n_batches=n_batches,
        gamma_tolerance=config.get("gamma_tol"),
        maxvol_iters=config.get("maxvol_iters"),
        n_refinement_iter=config.get("maxvol_refinement"),
        verbose=config.get("verbose", False),
    )
    _, active_set_dict, indices_dict = result
    inverse_dict = {
        key: np.linalg.pinv(value) if value.size else value
        for key, value in active_set_dict.items()
    }

    selected_indices: List[int] = []
    for values in indices_dict.values():
        if values is None:
            continue
        for idx in np.asarray(values).tolist():
            if idx >= 0:
                selected_indices.append(int(idx))
    selected_df = df.iloc[sorted(set(selected_indices))].copy()

    meta = {
        "config": config,
        "selected_indices": sorted(set(selected_indices)),
        "elements": elements,
        "gamma_tol": float(config.get("gamma_tol")),
    }
    return ActiveState(selected_df, inverse_dict, model_path, "ace", meta)


def build_active_state(
    df: pd.DataFrame,
    model_path: str | Path,
    backend: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> ActiveState:
    """Build an active state from a collected dataset."""
    _ensure_ase_atoms(df)
    backend = _resolve_backend(backend)
    path = Path(model_path)
    defaults = NEP_DEFAULTS if backend == "nep" else ACE_DEFAULTS
    merged_config = _merge_config(defaults, config)

    if backend == "nep":
        return _build_nep_state(df, path, merged_config)
    return _build_ace_state(df, path, merged_config)


def _annotate_gamma_nep(
    df: pd.DataFrame,
    model_path: Path,
    state: ActiveState,
    config: Dict[str, Any],
) -> pd.DataFrame:
    if _nep_gamma_scores is None:
        raise ImportError("calorine is required for NEP gamma scoring.")
    structures: Sequence[Any] = df["ase_atoms"].tolist()
    gamma_atoms = _nep_gamma_scores(
        structures,
        str(model_path),
        state.asi,
        batch_size=config.get("projection_batch_size", NEP_DEFAULTS["projection_batch_size"]),
        show_progress=config.get("show_progress", False),
    )
    max_gamma: List[float] = []
    for atoms in gamma_atoms:
        gamma = atoms.arrays.get("gamma")
        if gamma is None or len(gamma) == 0:
            max_gamma.append(float("nan"))
        else:
            max_gamma.append(float(np.max(gamma)))
    annotated = df.copy()
    annotated["max_gamma"] = max_gamma
    return annotated


def _annotate_gamma_ace(
    df: pd.DataFrame,
    model_path: Path,
    state: ActiveState,
    config: Dict[str, Any],
) -> pd.DataFrame:
    components = _import_pyace_components()
    load_ace_calculator = components["load_ace_calculator"]

    calc = load_ace_calculator(str(model_path))
    asi_list = [state.asi[k] for k in sorted(state.asi.keys())]
    calc.set_active_set(asi_list)

    max_gamma: List[float] = []
    for atoms in df["ase_atoms"]:
        atoms_copy = atoms.copy()
        atoms_copy.calc = calc
        atoms_copy.get_potential_energy()
        gamma = calc.results.get("gamma")
        if gamma is None or len(gamma) == 0:
            max_gamma.append(float("nan"))
        else:
            max_gamma.append(float(np.max(gamma)))
    annotated = df.copy()
    annotated["max_gamma"] = max_gamma
    return annotated


def _filter_by_gamma(df: pd.DataFrame, threshold: Optional[float]) -> pd.DataFrame:
    if threshold is None:
        return df
    return df[df["max_gamma"] > threshold].copy()


def _select_nep(
    df: pd.DataFrame,
    model_path: Path,
    config: Dict[str, Any],
    max_to_select: Optional[int],
) -> pd.DataFrame:
    if _nep_select_active_set is None:
        raise ImportError("calorine is required for NEP selection.")
    if df.empty:
        return df.copy()
    structures: Sequence[Any] = df["ase_atoms"].tolist()
    _, indices = _nep_select_active_set(
        structures,
        str(model_path),
        batch_size=config.get("batch_size"),
        projection_batch_size=config.get("projection_batch_size"),
        gamma_tol=config.get("gamma_tol"),
        maxvol_iter=config.get("maxvol_iter"),
        n_refinement=config.get("n_refinement"),
        show_progress=config.get("show_progress", False),
        write_asi=False,
    )
    if max_to_select and max_to_select > 0:
        indices = indices[:max_to_select]
    return df.iloc[indices].copy()


def _select_ace(
    df: pd.DataFrame,
    model_path: Path,
    config: Dict[str, Any],
    max_to_select: Optional[int],
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    components = _import_pyace_components()
    BBasisConfiguration = components["BBasisConfiguration"]
    select_structures_maxvol = components["select_structures_maxvol"]

    bconf = BBasisConfiguration(str(model_path))
    selected = select_structures_maxvol(
        df=df,
        bconf=bconf,
        extra_A0_projections_dict=None,
        batch_size_option=config.get("batch_size_option", "auto"),
        gamma_tolerance=config.get("gamma_tol"),
        max_structures=max_to_select if max_to_select and max_to_select > 0 else config.get("max_structures", -1),
        maxvol_iters=config.get("maxvol_iters"),
        maxvol_refinement=config.get("maxvol_refinement"),
        verbose=config.get("verbose", False),
    )
    return selected.copy()


def score_and_select(
    df: pd.DataFrame,
    model_path: str | Path,
    backend: Optional[str],
    state: ActiveState,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Annotate gamma values and perform optional D-optimal selection."""
    _ensure_ase_atoms(df)
    backend = _resolve_backend(backend)
    state.require_backend(backend)
    path = Path(model_path)

    defaults = NEP_DEFAULTS if backend == "nep" else ACE_DEFAULTS
    merged_config = _merge_config(defaults, config)

    if backend == "nep":
        annotated = _annotate_gamma_nep(df, path, state, merged_config)
    else:
        annotated = _annotate_gamma_ace(df, path, state, merged_config)

    df["max_gamma"] = annotated["max_gamma"].values
    candidate_df = _filter_by_gamma(annotated, merged_config.get("gamma_threshold"))

    if backend == "nep":
        return _select_nep(candidate_df, path, merged_config, merged_config.get("max_to_select"))
    return _select_ace(candidate_df, path, merged_config, merged_config.get("max_to_select"))


def persist_active_state(
    state: ActiveState,
    prefix: str | Path,
    *,
    include_metadata: bool = True,
    dataframe: Optional[pd.DataFrame] = None,
) -> Dict[str, Path]:
    prefix = Path(prefix)
    stem = prefix if prefix.suffix == "" else prefix.with_suffix("")
    df_path = stem.with_suffix(".pckl.gzip")
    asi_path = stem.with_suffix(".asi")
    meta_path = stem.with_suffix(".meta.json")

    target_df = dataframe if dataframe is not None else state.df
    mio.write(target_df, df_path)

    if state.backend == "nep":
        if _nep_save_asi is None:
            raise ImportError("calorine is required to save NEP active sets.")
        _nep_save_asi(state.asi, asi_path)
    else:
        components = _import_pyace_components()
        save_active_inverse_set = components["save_active_inverse_set"]
        save_active_inverse_set(str(asi_path), state.asi, elements_name=state.meta.get("elements"))

    if include_metadata:
        meta = state.meta.copy()
        meta.update({"backend": state.backend, "model_path": str(state.model_path)})
        meta_path.write_text(json.dumps(meta, indent=2))
    elif meta_path.exists():
        meta_path.unlink()

    return {"dataframe": df_path, "asi": asi_path, "metadata": meta_path}


def load_active_state(
    *,
    pickle_path: Optional[str | Path] = None,
    asi_path: Optional[str | Path] = None,
    metadata_path: Optional[str | Path] = None,
    backend: Optional[str] = None,
    model_path: Optional[str | Path] = None,
) -> ActiveState:
    meta: Dict[str, Any] = {}
    if metadata_path and Path(metadata_path).exists():
        meta = json.loads(Path(metadata_path).read_text())
        backend = backend or meta.get("backend")
        model_path = model_path or meta.get("model_path")

    backend = _resolve_backend(backend)
    if not asi_path:
        raise ValueError("asi_path is required to load an active state.")

    df = pd.DataFrame()
    if pickle_path and Path(pickle_path).exists():
        df = mio.read(pickle_path)

    if backend == "nep":
        if _nep_load_asi is None:
            raise ImportError("calorine is required to load NEP active sets.")
        asi = _nep_load_asi(asi_path)
    else:
        components = _import_pyace_components()
        load_active_inverse_set = components["load_active_inverse_set"]
        asi = load_active_inverse_set(asi_path)

    return ActiveState(df, asi, Path(model_path) if model_path else Path("."), backend, meta)


__all__ = [
    "ActiveState",
    "build_active_state",
    "score_and_select",
    "persist_active_state",
    "load_active_state",
]
