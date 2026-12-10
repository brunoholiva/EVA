"""Typed TOML configuration and validation for EVA."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

VALID_SOLVERS = ("pycma", "naive")
_VALID_TOP_SECTIONS = frozenset({"meta", "cma", "models", "run"})


def _check_known_fields(section: str, data: dict[str, Any], cls: type[Any]) -> None:
    """Raise ``ValueError`` if *data* contains unknown keys for dataclass *cls*."""
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}")


@dataclass
class CMAConfig:
    """Hyperparameters for independent ``pycma`` walkers and Stage 1 screening.

    Parameters
    ----------
    n_populations : int, default=5
        Number of independent CMA-ES walkers run in parallel.
    popsize : int, default=18
        Fixed population size per walker per generation.
    sigma0 : float, default=0.5
        Initial step size passed to ``cma.CMAEvolutionStrategy``.
    init_std : float, default=1.0
        Standard deviation for Gaussian ``x0`` sampling when no seed queue or
        ``init_pool_path`` is used (``0.0`` starts at the latent origin).
    stagnation_steps : int, default=0
        Restart a walker after this many consecutive steps without a novel
        improvement exceeding ``stagnation_tol`` (``0`` disables stagnation
        restarts).
    stagnation_tol : float, default=0.01
        Minimum novel ``P(active)`` improvement required to reset stagnation.
    resample_duplicates : int, default=0
        Pre-scoring latent resampling rounds for in-batch / previously seen
        SMILES duplicates.
    max_norm : float, default=0.0
        L2 radius cap for decoded proposals (``0.0`` disables projection).
    norm_penalty_alpha : float, default=0.05
        Quadratic penalty coefficient (Hansen CMA Tutorial App. B.5) applied to
        out-of-ball distance ``||z_raw - z_proj||^2`` when passing raw Gaussian
        samples to ``es.tell()``.
    init_pool_path : str, default=""
        Optional ``.npy`` file of unlabeled latent vectors used to sample
        walker initializations and Stage 1 screening batches.
    screen_budget : int, default=0
        Oracle-call budget reserved for Wave 1 unlabeled pool screening
        (requires ``init_pool_path``).
    rescreen_budget : int, default=0
        Oracle-call budget per demand-driven Wave 2+ refill (``0`` reuses
        ``screen_budget``).
    screen_min_dist : float, default=5.0
        Minimum unwhitened Euclidean latent distance between accepted Stage 1
        seeds and converged/active walker summits.
    seed_min_score : float, default=0.0
        Minimum Stage 1 ``P(active)`` required to treat a queued seed as warm.
        When ``> 0.0``, exhausting warm seeds triggers a fresh unlabeled screen
        wave if ``remaining_budget >= 2 * wave_budget`` (``0.0`` disables
        demand-driven re-screening).
    active_screen : bool, default=False
        When ``True``, Wave 1 screens ``k``-means pool medoids and Wave 2+
        screens spaced RBF-feature ridge UCB acquisitions fitted online to the
        run's own evaluated ``(z, P(active))`` pairs.
    ucb_beta : float, default=0.5
        Exploration weight ``beta`` in ``mu(z) + beta * sigma(z)`` used by
        ``active_screen`` on Wave 2+ refills.
    opts : dict, optional
        Extra keyword options forwarded verbatim to ``cma.CMAEvolutionStrategy``
        (e.g. ``CMA_diagonal_decoding = 1``, ``minstd = 0.22``).
    """

    n_populations: int = 5
    popsize: int = 18
    sigma0: float = 0.5
    init_std: float = 1.0
    stagnation_steps: int = 0
    stagnation_tol: float = 0.01
    resample_duplicates: int = 0
    max_norm: float = 0.0
    norm_penalty_alpha: float = 0.05
    init_pool_path: str = ""
    screen_budget: int = 0
    rescreen_budget: int = 0
    screen_min_dist: float = 5.0
    seed_min_score: float = 0.0
    active_screen: bool = False
    ucb_beta: float = 0.5
    opts: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate CMA-ES and Stage 1 screening hyperparameters."""
        if self.n_populations < 1:
            raise ValueError("cma.n_populations must be >= 1")
        if self.popsize < 2:
            raise ValueError("cma.popsize must be >= 2")
        if self.sigma0 <= 0.0:
            raise ValueError("cma.sigma0 must be > 0")
        if self.init_std < 0.0:
            raise ValueError("cma.init_std must be >= 0")
        if self.stagnation_steps < 0:
            raise ValueError("cma.stagnation_steps must be >= 0")
        if self.stagnation_tol < 0.0:
            raise ValueError("cma.stagnation_tol must be >= 0")
        if self.resample_duplicates < 0:
            raise ValueError("cma.resample_duplicates must be >= 0")
        if self.max_norm < 0.0:
            raise ValueError("cma.max_norm must be >= 0")
        if self.norm_penalty_alpha < 0.0:
            raise ValueError("cma.norm_penalty_alpha must be >= 0")
        if self.screen_budget < 0:
            raise ValueError("cma.screen_budget must be >= 0")
        if self.rescreen_budget < 0:
            raise ValueError("cma.rescreen_budget must be >= 0")
        if self.screen_min_dist < 0.0:
            raise ValueError("cma.screen_min_dist must be >= 0")
        if not (0.0 <= self.seed_min_score <= 1.0):
            raise ValueError("cma.seed_min_score must be in [0.0, 1.0]")
        if self.ucb_beta < 0.0:
            raise ValueError("cma.ucb_beta must be >= 0")
        if (self.screen_budget > 0 or self.active_screen) and not self.init_pool_path:
            raise ValueError(
                "cma.screen_budget > 0 or cma.active_screen requires cma.init_pool_path"
            )
        if (
            self.resample_duplicates > 0
            and bool(self.opts.get("CMA_mirrors", False))
            and self.opts.get("CMA_mirrormethod", 2) != 0
        ):
            raise ValueError(
                "cma.opts['CMA_mirrors'] with injected mirrors is incompatible with "
                "cma.resample_duplicates > 0 (resampling orphans pycma injected mirrors)"
            )

    @property
    def batch_size(self) -> int:
        """Total candidates proposed per step across all populations."""
        return self.n_populations * self.popsize


@dataclass
class ModelsConfig:
    """Model artifact paths and compute device."""

    vae_repo: str = "3BioCompBio/chembed-default"
    pca_path: str = ""
    predictor_path: str = "data/predictor/tabpfn_minimol.joblib"
    training_data_path: str = "data/predictor/predictor_training_data.csv"
    device: str = "cuda"


@dataclass
class RunConfig:
    """Execution, oracle-budget, and output parameters."""

    solver: str = "pycma"
    oracle_budget: int = 100_000
    hit_threshold: float = 0.5
    save_all: bool = False
    seed: int = 42
    output_dir: str = "results"
    run_name: str = "eva_run"

    def __post_init__(self) -> None:
        """Validate run settings."""
        if self.solver not in VALID_SOLVERS:
            raise ValueError(
                f"Unknown run.solver {self.solver!r}; expected {VALID_SOLVERS}"
            )
        if self.oracle_budget < 1:
            raise ValueError("run.oracle_budget must be >= 1")
        if not (0.0 <= self.hit_threshold <= 1.0):
            raise ValueError("run.hit_threshold must be in [0.0, 1.0]")


@dataclass
class Config:
    """Top-level EVA configuration loaded from TOML."""

    meta: dict[str, Any] = field(default_factory=dict)
    cma: CMAConfig = field(default_factory=CMAConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    run: RunConfig = field(default_factory=RunConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> Config:
        """Load and validate a :class:`Config` from a TOML file."""
        with Path(path).open("rb") as f:
            raw = tomllib.load(f)

        unknown_top = set(raw) - _VALID_TOP_SECTIONS
        if unknown_top:
            raise ValueError(
                f"Unknown top-level TOML section(s): {sorted(unknown_top)}; "
                f"expected subset of {sorted(_VALID_TOP_SECTIONS)}"
            )

        cma_raw = dict(raw.get("cma", {}))
        opts = dict(cma_raw.pop("opts", {}))
        _check_known_fields("cma", cma_raw, CMAConfig)

        models_raw = dict(raw.get("models", {}))
        _check_known_fields("models", models_raw, ModelsConfig)

        run_raw = dict(raw.get("run", {}))
        _check_known_fields("run", run_raw, RunConfig)

        return cls(
            meta=dict(raw.get("meta", {})),
            cma=CMAConfig(**cma_raw, opts=opts),
            models=ModelsConfig(**models_raw),
            run=RunConfig(**run_raw),
        )
