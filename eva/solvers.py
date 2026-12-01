"""Latent-space search solvers: multi-population ``pycma`` and random baseline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import cma
import numpy as np

from eva.config import CMAConfig

_RESERVED_OPTS = frozenset({"popsize", "randn", "seed"})


def _project_l2(x: np.ndarray, max_norm: float) -> np.ndarray:
    """Radially project 1D or 2D vectors onto the L2 ball ``||x||_2 <= max_norm``."""
    if max_norm <= 0.0:
        return x
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
    return x * scale


class _Randn:
    """Picklable standard-normal callable isolating a walker from global RNG."""

    def __init__(self, seed: int | np.random.SeedSequence) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, lam: int, dim: int) -> np.ndarray:
        """Draw a ``(lam, dim)`` standard-normal matrix."""
        return self.rng.standard_normal((lam, dim))


@dataclass(frozen=True)
class SolverStats:
    """Compact per-step diagnostics logged into ``curve.csv``."""

    walker_spread: float = 0.0
    mean_norm_mean: float = 0.0
    sigma_mean: float = 0.0
    sigma_min: float = 0.0
    axis_ratio_max: float = 0.0
    restarts: int = 0


@dataclass(frozen=True)
class WalkerState:
    """Per-walker state snapshot written to ``walkers.csv``."""

    walker_id: int
    popsize: int = 0
    steps: int = 0
    mean_norm: float = 0.0
    sigma: float = 0.0
    axis_ratio: float = 0.0
    restarts: int = 0
    steps_since_restart: int = 0


class Solver(Protocol):
    """Uniform ``ask`` / ``tell`` interface for latent-space search."""

    batch_size: int

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(z, walker_ids)`` for one batch step."""
        ...

    def tell(
        self,
        z: np.ndarray,
        objectives: np.ndarray,
        novel_mask: np.ndarray | None = None,
    ) -> None:
        """Update solver state from maximization *objectives*."""
        ...

    def stats(self) -> SolverStats:
        """Return current diagnostic summary."""
        ...

    def walker_states(self) -> list[WalkerState]:
        """Return per-walker state snapshots (empty for stateless baselines)."""
        ...


class CMAWalker:
    """One independent ``pycma`` CMA-ES population in continuous latent space.

    Supports Stage 1 screened seed queues, unlabeled ``init_pool`` sampling,
    Hansen Tutorial App. B.5 quadratic L2 boundary penalization, pre-scoring
    duplicate resampling, and novel-only stagnation restarts.
    """

    def __init__(
        self,
        walker_id: int,
        dim: int,
        cfg: CMAConfig,
        init_seed: int | np.random.SeedSequence,
        es_seed: int | np.random.SeedSequence,
        init_pool: np.ndarray | None = None,
        seed_queue: deque[tuple[np.ndarray, float]] | None = None,
    ) -> None:
        overlap = _RESERVED_OPTS.intersection(cfg.opts)
        if overlap:
            raise ValueError(
                f"cma.opts must not set {sorted(overlap)}; configure those on [cma]"
            )
        self.walker_id = walker_id
        self.dim = dim
        self._cfg = cfg
        self._init_rng = np.random.default_rng(init_seed)
        self._randn = _Randn(es_seed)
        self._init_pool = init_pool
        self._seed_queue = seed_queue
        self.steps = 0
        self.restarts = 0
        self.steps_since_restart = 0
        self._cycle_best = -np.inf
        self._stagnant_steps = 0
        self._last_raw_z: np.ndarray | None = None
        self._es = self._new_es()

    def _repair_x0(self, x: np.ndarray) -> np.ndarray:
        """Clamp an initial mean inside optional box bounds and L2 ball."""
        bounds = self._cfg.opts.get("bounds")
        if bounds is not None:
            lo, hi = bounds
            eps = 1e-6
            x = np.clip(x, float(lo) + eps, float(hi) - eps)
        if self._cfg.max_norm > 0.0:
            x = _project_l2(x, self._cfg.max_norm)
        return x

    def _sample_x0(self) -> tuple[np.ndarray, float]:
        """Draw initial mean ``x0`` and optional Stage 1 seed score."""
        if self._seed_queue:
            raw_seed, seed_score = self._seed_queue.popleft()
            return (
                self._repair_x0(np.asarray(raw_seed, dtype=np.float64).copy()),
                float(seed_score),
            )
        if self._init_pool is not None:
            idx = int(self._init_rng.integers(0, len(self._init_pool)))
            cand = np.asarray(self._init_pool[idx], dtype=np.float64).copy()
            return self._repair_x0(cand), -np.inf
        if self._cfg.init_std == 0.0:
            return self._repair_x0(np.zeros(self.dim, dtype=np.float64)), -np.inf
        cand = self._init_rng.normal(0.0, self._cfg.init_std, size=self.dim)
        return self._repair_x0(cand), -np.inf

    def _new_es(self) -> cma.CMAEvolutionStrategy:
        """Instantiate ``CMAEvolutionStrategy`` at ``x0`` and ``sigma0``."""
        x0, seed_score = self._sample_x0()
        self._cycle_best = float(seed_score)
        self._last_raw_z = None
        opts: dict[str, Any] = dict(self._cfg.opts)
        opts.setdefault("verbose", -9)
        opts["popsize"] = self._cfg.popsize
        opts["randn"] = self._randn
        opts["seed"] = np.nan
        return cma.CMAEvolutionStrategy(x0, self._cfg.sigma0, opts)

    def restart(self) -> None:
        """Reset cycle counters and spawn a fresh ``CMAEvolutionStrategy``."""
        self.restarts += 1
        self.steps_since_restart = 0
        self._cycle_best = -np.inf
        self._stagnant_steps = 0
        self._es = self._new_es()

    @property
    def popsize(self) -> int:
        """Population size per generation."""
        return int(self._es.popsize)

    @property
    def mean(self) -> np.ndarray:
        """Current distribution mean (repaired if bounds or ``max_norm`` are set)."""
        m = np.asarray(self._es.mean, dtype=np.float64)
        bh = getattr(self._es, "boundary_handler", None)
        if bh is not None and hasattr(bh, "repair"):
            m = np.asarray(bh.repair(m), dtype=np.float64)
        if self._cfg.max_norm > 0.0:
            m = _project_l2(m, self._cfg.max_norm)
        return m

    @property
    def mean_norm(self) -> float:
        """Euclidean distance ``||mean||_2`` from the latent origin."""
        return float(np.linalg.norm(self.mean))

    @property
    def sigma(self) -> float:
        """Effective geometric-mean coordinate std (reflects ``minstd`` / dd-CMA)."""
        stds = getattr(self._es, "stds", None)
        if stds is None or len(stds) == 0:
            return float(self._es.sigma)
        arr = np.maximum(np.asarray(stds, dtype=np.float64), 1e-12)
        return float(np.exp(np.mean(np.log(arr))))

    @property
    def axis_ratio(self) -> float:
        """Effective axis ratio ``max(max(stds)/min(stds), max(D)/min(D))``."""
        ratio = 1.0
        d_eig = getattr(self._es.sm, "D", None)
        if d_eig is not None and len(d_eig) > 0:
            d = np.asarray(d_eig, dtype=np.float64)
            ratio = max(ratio, float(np.max(d) / max(float(np.min(d)), 1e-12)))
        stds = getattr(self._es, "stds", None)
        if stds is not None and len(stds) > 0:
            s = np.asarray(stds, dtype=np.float64)
            ratio = max(ratio, float(np.max(s) / max(float(np.min(s)), 1e-12)))
        return ratio

    def _ask_pair(self, number: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(z_repaired, z_raw)`` keeping raw Gaussian samples for ``tell``."""
        raw_list = self._es.ask(number) if number is not None else self._es.ask()
        raw = np.asarray(raw_list, dtype=np.float64)
        repaired = _project_l2(raw, self._cfg.max_norm)
        if number is None:
            self._last_raw_z = raw.copy()
        return repaired, raw

    def ask(self, number: int | None = None) -> np.ndarray:
        """Propose ``(popsize, dim)`` or ``(number, dim)`` candidate vectors."""
        repaired, _ = self._ask_pair(number=number)
        return repaired

    def resample_indices(self, z_batch: np.ndarray, indices: list[int]) -> np.ndarray:
        """Replace candidate vectors at *indices* with fresh Gaussian samples."""
        if not indices:
            return z_batch
        fresh, fresh_raw = self._ask_pair(len(indices))
        sync_raw = self._last_raw_z is not None and len(self._last_raw_z) == len(
            z_batch
        )
        for idx, new_x, new_raw in zip(indices, fresh, fresh_raw):
            z_batch[idx] = new_x
            if sync_raw:
                assert self._last_raw_z is not None
                self._last_raw_z[idx] = new_raw
        return z_batch

    def tell(
        self,
        z: np.ndarray,
        objectives: np.ndarray,
        novel_mask: np.ndarray | None = None,
    ) -> None:
        """Feed maximization *objectives* (negated to losses) and restart if stopped."""
        objs = np.asarray(objectives, dtype=np.float64)
        losses = -objs

        # Hansen CMA Tutorial App. B.5 (Penalization): pass unrepaired Gaussian
        # samples to pycma and penalize out-of-ball distance quadratically so
        # step-size (CSA) and covariance updates are not distorted by projection.
        if (
            self._cfg.max_norm > 0.0
            and self._last_raw_z is not None
            and self._last_raw_z.shape == z.shape
        ):
            z_tell = self._last_raw_z
            if self._cfg.norm_penalty_alpha > 0.0:
                delta_sq = np.sum((z_tell - z) ** 2, axis=1)
                losses = losses + self._cfg.norm_penalty_alpha * delta_sq
        else:
            z_tell = z

        self._es.tell(z_tell, losses)
        self._last_raw_z = None
        self.steps += 1

        if novel_mask is not None:
            nmask = np.asarray(novel_mask, dtype=bool)
            step_best = float(np.max(objs[nmask])) if np.any(nmask) else -np.inf
        else:
            step_best = float(np.max(objs))

        tol = max(float(self._cfg.stagnation_tol), 1e-12)
        if step_best >= 0.0 and (
            not np.isfinite(self._cycle_best) or step_best > self._cycle_best + tol
        ):
            self._cycle_best = step_best
            self._stagnant_steps = 0
        else:
            self._stagnant_steps += 1

        stagnated = (
            self._cfg.stagnation_steps > 0
            and self._stagnant_steps >= self._cfg.stagnation_steps
        )
        if self._es.stop() or stagnated:
            self.restart()
        else:
            self.steps_since_restart += 1

    def state(self) -> WalkerState:
        """Snapshot current walker diagnostics."""
        return WalkerState(
            walker_id=self.walker_id,
            popsize=self.popsize,
            steps=self.steps,
            mean_norm=self.mean_norm,
            sigma=self.sigma,
            axis_ratio=self.axis_ratio,
            restarts=self.restarts,
            steps_since_restart=self.steps_since_restart,
        )


class MultiCMA:
    """Runs *K* independent :class:`CMAWalker` populations sharing a Stage 1 seed queue."""

    def __init__(self, dim: int, cfg: CMAConfig, seed: int) -> None:
        self.dim = dim
        self._cfg = cfg
        init_pool: np.ndarray | None = None
        if cfg.init_pool_path:
            loaded = np.asarray(np.load(cfg.init_pool_path), dtype=np.float64)
            if loaded.ndim != 2 or loaded.shape[1] != dim or len(loaded) == 0:
                raise ValueError(
                    f"init_pool at {cfg.init_pool_path!r} has shape {loaded.shape}, "
                    f"expected (N>=1, {dim})"
                )
            init_pool = loaded
        self._init_pool = init_pool
        self._seed_queue: deque[tuple[np.ndarray, float]] = deque()
        streams = np.random.SeedSequence(seed).spawn(2 * cfg.n_populations + 1)
        self._screen_rng = np.random.default_rng(streams[-1])
        self.walkers = [
            CMAWalker(
                i,
                dim,
                cfg,
                streams[2 * i],
                streams[2 * i + 1],
                init_pool=init_pool,
                seed_queue=self._seed_queue,
            )
            for i in range(cfg.n_populations)
        ]
        self.batch_size = sum(w.popsize for w in self.walkers)
        self._slices: list[tuple[int, int]] = []

    def sample_screen_batch(self, n: int) -> np.ndarray:
        """Draw up to *n* unique rows from ``init_pool`` for Stage 1 screening."""
        if self._init_pool is None or len(self._init_pool) == 0 or n <= 0:
            return np.empty((0, self.dim), dtype=np.float64)
        k = min(int(n), len(self._init_pool))
        idx = self._screen_rng.choice(len(self._init_pool), size=k, replace=False)
        return np.asarray(self._init_pool[idx], dtype=np.float64).copy()

    def set_seed_queue(
        self, seeds: list[np.ndarray] | list[tuple[np.ndarray, float]]
    ) -> None:
        """Load Stage 1 screened seeds into the shared queue and reinitialize walkers."""
        self._seed_queue.clear()
        for item in seeds:
            if isinstance(item, tuple):
                s, score = item
                self._seed_queue.append(
                    (np.asarray(s, dtype=np.float64).copy(), float(score))
                )
            else:
                self._seed_queue.append(
                    (np.asarray(item, dtype=np.float64).copy(), -np.inf)
                )
        for w in self.walkers:
            w._es = w._new_es()

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """Ask all walkers and concatenate proposals into ``(batch_size, dim)``."""
        xs: list[np.ndarray] = []
        wids: list[np.ndarray] = []
        slices: list[tuple[int, int]] = []
        pos = 0
        for w in self.walkers:
            x = w.ask()
            n = len(x)
            xs.append(x)
            wids.append(np.full(n, w.walker_id, dtype=np.int64))
            slices.append((pos, pos + n))
            pos += n
        self._slices = slices
        self.batch_size = pos
        return np.concatenate(xs, axis=0), np.concatenate(wids, axis=0)

    def resample_batch(
        self, z_batch: np.ndarray, duplicate_indices: list[int]
    ) -> np.ndarray:
        """Resample candidate vectors at *duplicate_indices* using respective walkers."""
        if not duplicate_indices or not self._slices:
            return z_batch
        idx_set = set(duplicate_indices)
        for w, (s, e) in zip(self.walkers, self._slices):
            w_dups = [k - s for k in range(s, e) if k in idx_set]
            if w_dups:
                w.resample_indices(z_batch[s:e], w_dups)
        return z_batch

    def tell(
        self,
        z: np.ndarray,
        objectives: np.ndarray,
        novel_mask: np.ndarray | None = None,
    ) -> None:
        """Slice batch objectives back to each walker."""
        if len(self._slices) != len(self.walkers):
            raise RuntimeError("tell() called before ask()")
        for w, (s, e) in zip(self.walkers, self._slices):
            nm = novel_mask[s:e] if novel_mask is not None else None
            w.tell(z[s:e], objectives[s:e], novel_mask=nm)

    def stats(self) -> SolverStats:
        """Aggregate walker spread, mean norms, sigmas, axis ratios, and restarts."""
        means = np.stack([w.mean for w in self.walkers], axis=0)
        mean_norms = np.linalg.norm(means, axis=1)
        sigmas = [w.sigma for w in self.walkers]
        ratios = [w.axis_ratio for w in self.walkers]
        spread = float(np.mean(np.std(means, axis=0))) if len(self.walkers) > 1 else 0.0
        return SolverStats(
            walker_spread=spread,
            mean_norm_mean=float(np.mean(mean_norms)),
            sigma_mean=float(np.mean(sigmas)),
            sigma_min=float(np.min(sigmas)),
            axis_ratio_max=float(np.max(ratios)),
            restarts=sum(w.restarts for w in self.walkers),
        )

    def walker_states(self) -> list[WalkerState]:
        """Return per-walker state snapshots in ``walker_id`` order."""
        return [w.state() for w in self.walkers]


class NaiveSolver:
    """Unconditional ``N(0, I)`` random-prior baseline."""

    def __init__(self, dim: int, batch_size: int, seed: int) -> None:
        self.dim = dim
        self.batch_size = batch_size
        self._rng = np.random.default_rng(seed)

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(batch_size, dim)`` from ``N(0, I)``."""
        z = self._rng.standard_normal((self.batch_size, self.dim))
        return z, np.full(self.batch_size, -1, dtype=np.int64)

    def tell(
        self,
        z: np.ndarray,
        objectives: np.ndarray,
        novel_mask: np.ndarray | None = None,
    ) -> None:
        """No-op for stateless sampling."""

    def stats(self) -> SolverStats:
        """Return zeroed diagnostics."""
        return SolverStats()

    def walker_states(self) -> list[WalkerState]:
        """Stateless baseline has no CMA walkers."""
        return []


def build_solver(
    name: str, dim: int, cfg: CMAConfig, seed: int
) -> MultiCMA | NaiveSolver:
    """Construct ``MultiCMA`` (``'pycma'``) or ``NaiveSolver`` (``'naive'``)."""
    if name == "pycma":
        return MultiCMA(dim=dim, cfg=cfg, seed=seed)
    if name == "naive":
        return NaiveSolver(dim=dim, batch_size=cfg.batch_size, seed=seed)
    raise ValueError(f"Unknown solver {name!r}; expected 'pycma' or 'naive'")
