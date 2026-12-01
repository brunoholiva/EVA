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
    canonicalize_smiles,
    circle_metrics,
    generic_scaffold,
    greedy_circle_indices,
    load_training_active_fps,
    max_circles,
)
from eva.config import VALID_SOLVERS, CMAConfig, Config, ModelsConfig, RunConfig

__all__ = [
    "CIRCLE_DISTANCE_THRESHOLD",
    "CIRCLE_SHUFFLE_SEED",
    "CIRCLE_SHUFFLE_TRIALS",
    "CMAConfig",
    "CircleMetrics",
    "Config",
    "ModelsConfig",
    "NOVELTY_SIM_THRESHOLD",
    "RunConfig",
    "VALID_SOLVERS",
    "canonicalize_smiles",
    "circle_metrics",
    "generic_scaffold",
    "greedy_circle_indices",
    "load_training_active_fps",
    "max_circles",
]
