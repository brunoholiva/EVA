"""EVA: Evolution of Viable Antibiotics.

Two-stage unlabeled ChEMBL screening + multi-population CMA-ES search in
ChemBed's continuous latent space, scored by MiniMol 512D + TabPFN v3.5.
"""

from __future__ import annotations

from eva.chemistry import (
    CIRCLE_DISTANCE_THRESHOLD,
    CIRCLE_SHUFFLE_SEED,
    CIRCLE_SHUFFLE_TRIALS,
    NOVELTY_SIM_THRESHOLD,
    CircleMetrics,
    best_circle_indices,
    canonicalize_smiles,
    circle_metrics,
    generic_scaffold,
    greedy_circle_indices,
    load_training_active_fps,
    max_circles,
    read_activity_csv,
)
from eva.config import VALID_SOLVERS, CMAConfig, Config, ModelsConfig, RunConfig

__all__ = [
    "CIRCLE_DISTANCE_THRESHOLD",
    "CIRCLE_SHUFFLE_SEED",
    "CIRCLE_SHUFFLE_TRIALS",
    "NOVELTY_SIM_THRESHOLD",
    "VALID_SOLVERS",
    "CMAConfig",
    "CircleMetrics",
    "Config",
    "ModelsConfig",
    "RunConfig",
    "best_circle_indices",
    "canonicalize_smiles",
    "circle_metrics",
    "generic_scaffold",
    "greedy_circle_indices",
    "load_training_active_fps",
    "max_circles",
    "read_activity_csv",
]
