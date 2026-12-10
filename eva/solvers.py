"""Latent-space search solvers: Stage 1 ``PoolScreener``, multi-population ``pycma``, and random baseline."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import cma
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from sklearn.cluster import MiniBatchKMeans

from eva.config import CMAConfig

_RESERVED_OPTS = frozenset({"popsize", "randn", "seed"})
_NYSTROEM_MAX_LANDMARKS = 2048
_UCB_PRED_CHUNK = 10_000
_UCB_RBF_BANDWIDTH_SCALE = 1.2
_UCB_RIDGE_ALPHA = 0.5
_MEDOID_BATCH_SIZE = 4096
_MEDOID_MAX_ITER = 15


def spaced_indices(
    z_cand: np.ndarray,
    scores: np.ndarray,
    min_dist: float,
    *,
    prior_z: Sequence[np.ndarray] | None = None,
    k: int | None = None,
    backfill: bool = False,
) -> np.ndarray:
    """Select candidate indices ranked by descending *scores* and spaced by *min_dist*.

    Parameters
    ----------
    z_cand : np.ndarray
        ``(n, d)`` candidate latent vectors.
    scores : np.ndarray
        ``(n,)`` priority scores sorted descending.
    min_dist : float
        Minimum Euclidean distance between accepted candidates (and *prior_z*).
    prior_z : sequence of np.ndarray, optional
        Previously accepted vectors that new picks must also clear by *min_dist*.
    k : int, optional
        Maximum number of indices to return (``None`` returns all spaced picks).
    backfill : bool, default=False
        When ``True`` and fewer than *k* candidates clear *min_dist*, append
        highest-scoring rejected indices until *k* indices are returned.
    """
    n_cand = len(z_cand)
    if n_cand == 0 or (k is not None and k <= 0):
        return np.empty(0, dtype=np.int64)

    order = np.argsort(-scores)
    limit = n_cand if k is None else min(int(k), n_cand)
    if min_dist <= 0.0 or (backfill and k is not None and k >= n_cand):
        return order[:limit].astype(np.int64)

    # Use ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b via BLAS dgemv to avoid (n_acc, d) copies
    min_d2 = float(min_dist) ** 2
    sq_norms = np.einsum("ij,ij->i", z_cand, z_cand)
    n_prior = len(prior_z) if prior_z is not None else 0
    cap = n_prior + limit
    accepted = np.empty((cap, z_cand.shape[1]), dtype=np.float64)
    accepted_sq = np.empty(cap, dtype=np.float64)
    n_acc = 0
    if n_prior > 0:
        prior_arr = np.asarray(prior_z, dtype=np.float64)
        accepted[:n_prior] = prior_arr
        accepted_sq[:n_prior] = np.einsum("ij,ij->i", prior_arr, prior_arr)
        n_acc = n_prior

    chosen: list[int] = []
    rejected: list[int] = []
    for idx in order:
        i = int(idx)
        zi = z_cand[i]
        zi_sq = sq_norms[i]
        if n_acc == 0:
            clear = True
        else:
            d2 = np.maximum(
                0.0, accepted_sq[:n_acc] + zi_sq - 2.0 * (accepted[:n_acc] @ zi)
            )
            clear = float(np.min(d2)) >= min_d2

        if clear:
            accepted[n_acc] = zi
            accepted_sq[n_acc] = zi_sq
            n_acc += 1
            chosen.append(i)
            if len(chosen) >= limit:
                break
        elif backfill:
            rejected.append(i)

    if backfill and len(chosen) < limit:
        chosen.extend(rejected[: limit - len(chosen)])
    return np.asarray(chosen, dtype=np.int64)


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


class PoolScreener:
    """Unlabeled latent pool manager and online RBF-UCB Stage 1 active scout.

    Owns the unlabeled initialization pool, without-replacement Stage 1 batch
    selection (random, Wave 1 ``MiniBatchKMeans`` medoids, or Wave 2+ unweighted
    RBF-feature ridge UCB), online ``(z, P(active))`` observations, and the
    shared walker seed queue.
    """

    def __init__(
        self,
        dim: int,
        cfg: CMAConfig,
        rng: np.random.Generator,
        latent_scales: np.ndarray | None = None,
        *,
        needs_rescreen_fn: Callable[[], bool] | None = None,
        on_reinit_all: Callable[[], None] | None = None,
        on_resolve_pending: Callable[[], None] | None = None,
        active_means_fn: Callable[[], list[np.ndarray]] | None = None,
    ) -> None:
        self.dim = dim
        self._cfg = cfg
        self._rng = rng
        self._needs_rescreen_fn = needs_rescreen_fn
        self._on_reinit_all = on_reinit_all
        self._on_resolve_pending = on_resolve_pending
        self._active_means_fn = active_means_fn

        if latent_scales is not None:
            sc = np.asarray(latent_scales, dtype=np.float64)
            if sc.shape != (dim,):
                raise ValueError(
                    f"latent_scales has shape {sc.shape}, expected ({dim},)"
                )
            self._latent_scales = sc.copy()
        else:
            self._latent_scales = np.ones(dim, dtype=np.float64)

        init_pool: np.ndarray | None = None
        if cfg.init_pool_path:
            loaded = np.asarray(np.load(cfg.init_pool_path), dtype=np.float64)
            if loaded.ndim != 2 or loaded.shape[1] != dim or len(loaded) == 0:
                raise ValueError(
                    f"init_pool at {cfg.init_pool_path!r} has shape {loaded.shape}, "
                    f"expected (N>=1, {dim})"
                )
            init_pool = loaded
        self.pool = init_pool
        self._unscreened_mask = (
            np.ones(len(init_pool), dtype=bool)
            if init_pool is not None
            else np.zeros(0, dtype=bool)
        )
        self.obs_z: list[np.ndarray] = []
        self.obs_p: list[float] = []
        self.seed_queue: deque[tuple[np.ndarray, float]] = deque()
        self._popped_seeds: list[np.ndarray] = []
        self._converged_summits: list[np.ndarray] = []

    @property
    def latent_scales(self) -> np.ndarray:
        """Per-axis scale vector mapping search coordinates to unwhitened latent space."""
        return self._latent_scales

    @property
    def has_unscreened_pool(self) -> bool:
        """Whether unscreened rows remain in ``pool``."""
        return bool(np.any(self._unscreened_mask))

    @property
    def needs_rescreen(self) -> bool:
        """Whether at least one walker awaits a Stage 1 screen refill."""
        return bool(self._needs_rescreen_fn()) if self._needs_rescreen_fn else False

    @property
    def popped_seeds(self) -> list[np.ndarray]:
        """Latent seeds already popped by walkers across the run."""
        return list(self._popped_seeds)

    @property
    def popped_seeds_buffer(self) -> list[np.ndarray]:
        """Mutable list shared with walkers to record newly popped seeds."""
        return self._popped_seeds

    @property
    def converged_summits_buffer(self) -> list[np.ndarray]:
        """Mutable list shared with walkers to record converged climb summits."""
        return self._converged_summits

    @property
    def taboo_points(self) -> list[np.ndarray]:
        """All popped seeds, converged summits, and currently climbing walker means."""
        pts: list[np.ndarray] = [*self._popped_seeds, *self._converged_summits]
        if self._active_means_fn is not None:
            pts.extend(self._active_means_fn())
        return pts

    @property
    def unpopped_seeds(self) -> list[tuple[np.ndarray, float]]:
        """Queued ``(z, score)`` seeds not yet popped by any walker."""
        return list(self.seed_queue)

    def resolve_pending_restarts(self) -> None:
        """Complete any deferred walker restarts when no refill wave will run."""
        if self._on_resolve_pending is not None:
            self._on_resolve_pending()

    def record_screen_observations(self, z: np.ndarray, p_active: np.ndarray) -> None:
        """Append Stage 1 evaluated ``(z, P(active))`` pairs for active screening."""
        if not self._cfg.active_screen or len(z) == 0:
            return
        z_arr = np.asarray(z, dtype=np.float64)
        p_arr = np.asarray(p_active, dtype=np.float64)
        finite = np.isfinite(p_arr) & (p_arr >= 0.0)
        for row, val in zip(z_arr[finite], p_arr[finite], strict=True):
            self.obs_z.append(row.copy())
            self.obs_p.append(float(val))

    def _select_medoids(self, avail: np.ndarray, k: int) -> np.ndarray:
        """Pick *k* space-filling pool indices via unwhitened ``MiniBatchKMeans`` medoids."""
        assert self.pool is not None
        x_scaled = (self.pool[avail] * self._latent_scales).astype(np.float32)
        km_seed = int(self._rng.integers(0, 2**31 - 1))
        init_size = 30_000 if len(avail) > 100_000 else None
        km = MiniBatchKMeans(
            n_clusters=k,
            init_size=init_size,
            batch_size=min(_MEDOID_BATCH_SIZE, len(avail)),
            n_init=1,
            max_iter=_MEDOID_MAX_ITER,
            random_state=km_seed,
        )
        labels = km.fit_predict(x_scaled)
        centers = km.cluster_centers_
        diff = x_scaled - centers[labels]
        d_sq = np.einsum("ij,ij->i", diff, diff)
        order = np.argsort(d_sq)
        _, first_pos = np.unique(labels[order], return_index=True)
        medoid_local = order[np.sort(first_pos)]
        if len(medoid_local) < k:
            chosen_mask = np.zeros(len(avail), dtype=bool)
            chosen_mask[medoid_local] = True
            rem_local = np.flatnonzero(~chosen_mask)
            extra = self._rng.choice(
                rem_local, size=k - len(medoid_local), replace=False
            )
            medoid_local = np.concatenate([medoid_local, extra])
        return avail[medoid_local[:k]]

    def _select_surrogate_ucb(self, avail: np.ndarray, k: int) -> np.ndarray:
        """Pick *k* spaced unscreened pool indices maximizing unweighted Stage 1 RBF-ridge UCB.

        Fits an unweighted ridge regressor over up to 2,048 uniformly subsampled
        Stage 1 RBF landmarks in unwhitened PCA coordinates using a Cholesky
        factorization of ``Phi^T Phi + alpha I``, combines predicted mean with
        RBF-feature uncertainty ``sqrt(phi(x)^T G^{-1} phi(x))`` (which stays on
        the interior data manifold in 100D), and spaces acquisitions by
        ``screen_min_dist`` in unwhitened latent coordinates.
        """
        assert self.pool is not None
        x_tr = np.asarray(self.obs_z, dtype=np.float64) * self._latent_scales
        y_tr = np.asarray(self.obs_p, dtype=np.float64)

        n_landmarks = min(_NYSTROEM_MAX_LANDMARKS, len(x_tr))
        lm_idx = (
            self._rng.choice(len(x_tr), size=n_landmarks, replace=False)
            if len(x_tr) > n_landmarks
            else np.arange(len(x_tr))
        )
        landmarks = x_tr[lm_idx]

        scale_var = max(float(np.mean(self._latent_scales**2)), 1e-12)
        gamma = 1.0 / (_UCB_RBF_BANDWIDTH_SCALE * float(self.dim) * scale_var)

        tr_sq = np.einsum("ij,ij->i", x_tr, x_tr)[:, None]
        lm_sq = np.einsum("ij,ij->i", landmarks, landmarks)[None, :]
        phi_tr = np.exp(
            -gamma * np.maximum(0.0, tr_sq + lm_sq - 2.0 * (x_tr @ landmarks.T))
        )

        gram = phi_tr.T @ phi_tr + _UCB_RIDGE_ALPHA * np.eye(
            len(landmarks), dtype=np.float64
        )
        chol_l, lower = cho_factor(gram, lower=True, check_finite=False)
        coef = cho_solve((chol_l, lower), phi_tr.T @ y_tr, check_finite=False)

        z_cand_white = self.pool[avail]
        x_cand = z_cand_white * self._latent_scales
        mu_all = np.empty(len(avail), dtype=np.float64)
        sig_all = np.empty(len(avail), dtype=np.float64)
        for start in range(0, len(avail), _UCB_PRED_CHUNK):
            end = min(start + _UCB_PRED_CHUNK, len(avail))
            sub = x_cand[start:end]
            sub_sq = np.einsum("ij,ij->i", sub, sub)[:, None]
            phi_sub = np.exp(
                -gamma * np.maximum(0.0, sub_sq + lm_sq - 2.0 * (sub @ landmarks.T))
            )
            mu_all[start:end] = phi_sub @ coef
            v = solve_triangular(chol_l, phi_sub.T, lower=True, check_finite=False)
            sig_all[start:end] = np.sqrt(np.einsum("ij,ij->j", v, v))

        mu_std = float(np.std(mu_all))
        sig_std = float(np.std(sig_all))
        if sig_std > 1e-12 and mu_std > 1e-12:
            sig_all = sig_all * (mu_std / sig_std)
        acq = mu_all + float(self._cfg.ucb_beta) * sig_all

        prior_z: list[np.ndarray] = self.taboo_points
        for z_q, p_q in self.seed_queue:
            if p_q >= self._cfg.seed_min_score:
                prior_z.append(z_q)
        prior_scaled = (
            np.asarray(prior_z, dtype=np.float64) * self._latent_scales
            if prior_z
            else None
        )
        chosen_local = spaced_indices(
            x_cand,
            acq,
            self._cfg.screen_min_dist,
            prior_z=prior_scaled,
            k=k,
            backfill=True,
        )
        return avail[chosen_local]

    def sample_screen_batch(self, n: int) -> np.ndarray:
        """Draw up to *n* unique unscreened rows from ``pool`` without replacement."""
        if self.pool is None or len(self.pool) == 0 or n <= 0:
            return np.empty((0, self.dim), dtype=np.float64)
        avail = np.flatnonzero(self._unscreened_mask)
        if len(avail) == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        k = min(int(n), len(avail))
        if not self._cfg.active_screen:
            if len(avail) == len(self.pool):
                idx = self._rng.choice(len(self.pool), size=k, replace=False)
            else:
                idx = avail[self._rng.choice(len(avail), size=k, replace=False)]
        elif k >= len(avail):
            idx = avail
        elif len(self.obs_p) == 0:
            idx = self._select_medoids(avail, k)
        else:
            idx = self._select_surrogate_ucb(avail, k)
        self._unscreened_mask[idx] = False
        return np.asarray(self.pool[idx], dtype=np.float64).copy()

    def set_seed_queue(
        self,
        seeds: Sequence[np.ndarray | tuple[np.ndarray, float]],
        *,
        reinit_all: bool = True,
    ) -> None:
        """Load Stage 1 screened seeds into the shared queue and notify walkers."""
        self.seed_queue.clear()
        for item in seeds:
            if isinstance(item, tuple):
                s, score = item
                self.seed_queue.append(
                    (np.asarray(s, dtype=np.float64).copy(), float(score))
                )
            else:
                self.seed_queue.append(
                    (np.asarray(item, dtype=np.float64).copy(), -np.inf)
                )
        if reinit_all:
            self._popped_seeds.clear()
            self._converged_summits.clear()
            if self._on_reinit_all is not None:
                self._on_reinit_all()
        else:
            self.resolve_pending_restarts()


class Solver(Protocol):
    """Uniform ``ask`` / ``tell`` interface for latent-space search."""

    batch_size: int
    screener: PoolScreener | None

    def resample_batch(
        self, z_batch: np.ndarray, duplicate_indices: list[int]
    ) -> np.ndarray:
        """Replace duplicate batch proposals in place if supported."""
        ...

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
        popped_seeds: list[np.ndarray] | None = None,
        converged_summits: list[np.ndarray] | None = None,
        latent_scales: np.ndarray | None = None,
        active_means_fn: Callable[[int], list[np.ndarray]] | None = None,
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
        self._popped_seeds = popped_seeds
        self._converged_summits = converged_summits
        self._latent_scales = (
            np.ones(dim, dtype=np.float64)
            if latent_scales is None
            else np.asarray(latent_scales, dtype=np.float64).copy()
        )
        self._active_means_fn = active_means_fn
        self.steps = 0
        self.restarts = 0
        self.steps_since_restart = 0
        self._cycle_best = -np.inf
        self._stagnant_steps = 0
        self._last_raw_z: np.ndarray | None = None
        self._pending_restart: bool = False
        self._summit_recorded: bool = False
        self._es = self._new_es()

    def _repair_x0(self, x: np.ndarray) -> np.ndarray:
        """Clamp an initial mean inside optional box bounds and L2 ball."""
        bounds = self._cfg.opts.get("bounds")
        if bounds is not None:
            lo, hi = bounds
            eps = 1e-6
            lo_b = -np.inf if lo is None else np.asarray(lo, dtype=np.float64) + eps
            hi_b = np.inf if hi is None else np.asarray(hi, dtype=np.float64) - eps
            x = np.clip(x, lo_b, hi_b)
        if self._cfg.max_norm > 0.0:
            x = _project_l2(x, self._cfg.max_norm)
        return x

    def _is_clear_of_taboo(self, z_cand: np.ndarray) -> bool:
        """Return ``True`` when *z_cand* clears prior seeds, summits, and active walkers."""
        min_dist = float(self._cfg.screen_min_dist)
        if min_dist <= 0.0:
            return True
        taboo: list[np.ndarray] = []
        if self._popped_seeds:
            taboo.extend(self._popped_seeds)
        if self._converged_summits:
            taboo.extend(self._converged_summits)
        if self._active_means_fn is not None:
            taboo.extend(self._active_means_fn(self.walker_id))
        if not taboo:
            return True
        diff = (np.asarray(taboo, dtype=np.float64) - z_cand) * self._latent_scales
        min_d2 = float(np.min(np.einsum("ij,ij->i", diff, diff)))
        return min_d2 >= min_dist * min_dist

    def _prune_colliding_queue_head(self) -> None:
        """Discard queued head seeds that collide with a converged or active walker."""
        if self._seed_queue is None or self._cfg.screen_min_dist <= 0.0:
            return
        while self._seed_queue:
            head_z, _ = self._seed_queue[0]
            if self._is_clear_of_taboo(np.asarray(head_z, dtype=np.float64)):
                break
            self._seed_queue.popleft()

    def _record_converged_summit(self) -> None:
        """Append the converged distribution mean into ``_converged_summits`` once per climb."""
        target = (
            self._converged_summits
            if self._converged_summits is not None
            else self._popped_seeds
        )
        if (
            not self._summit_recorded
            and self.steps_since_restart > 0
            and target is not None
        ):
            target.append(self.mean)
            self._summit_recorded = True

    def _sample_x0(self) -> tuple[np.ndarray, float]:
        """Draw initial mean ``x0`` and optional Stage 1 seed score."""
        self._prune_colliding_queue_head()
        if self._seed_queue:
            raw_seed, seed_score = self._seed_queue.popleft()
            arr = np.asarray(raw_seed, dtype=np.float64).copy()
            if self._popped_seeds is not None:
                self._popped_seeds.append(arr)
            return self._repair_x0(arr), float(seed_score)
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
        self._summit_recorded = False
        opts: dict[str, Any] = dict(self._cfg.opts)
        opts.setdefault("verbose", -9)
        opts["popsize"] = self._cfg.popsize
        opts["randn"] = self._randn
        opts["seed"] = np.nan
        return cma.CMAEvolutionStrategy(x0, self._cfg.sigma0, opts)

    @property
    def pending_restart(self) -> bool:
        """Whether this walker deferred restarting until a Stage 1 refill."""
        return self._pending_restart

    def reset_from_queue(self) -> None:
        """Reinitialize ``_es`` from the seed queue without counting a restart."""
        self._pending_restart = False
        self.steps_since_restart = 0
        self._stagnant_steps = 0
        self._es = self._new_es()

    def restart(self, *, defer_if_cold: bool = False) -> None:
        """Reset cycle counters and spawn a fresh ``CMAEvolutionStrategy``."""
        self._record_converged_summit()
        self._prune_colliding_queue_head()
        if (
            defer_if_cold
            and self._cfg.seed_min_score > 0.0
            and self._seed_queue is not None
            and (
                not self._seed_queue
                or self._seed_queue[0][1] < self._cfg.seed_min_score
            )
        ):
            self._pending_restart = True
            return
        self._pending_restart = False
        self.restarts += 1
        self.steps_since_restart = 0
        self._cycle_best = -np.inf
        self._stagnant_steps = 0
        self._es = self._new_es()

    def complete_pending_restart(self) -> None:
        """Instantiate ``_es`` for a walker whose restart awaited a screen refill."""
        if self._pending_restart:
            self.restart(defer_if_cold=False)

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
        if self._pending_restart:
            self.complete_pending_restart()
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
        for idx, new_x, new_raw in zip(indices, fresh, fresh_raw, strict=True):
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
        self.steps_since_restart += 1
        if self._es.stop() or stagnated:
            self.restart(defer_if_cold=True)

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
    """Runs *K* independent :class:`CMAWalker` populations backed by :class:`PoolScreener`."""

    def __init__(
        self,
        dim: int,
        cfg: CMAConfig,
        seed: int,
        latent_scales: np.ndarray | None = None,
    ) -> None:
        self.dim = dim
        self._cfg = cfg
        streams = np.random.SeedSequence(seed).spawn(2 * cfg.n_populations + 1)
        self.walkers: list[CMAWalker] = []
        self.screener: PoolScreener = PoolScreener(
            dim=dim,
            cfg=cfg,
            rng=np.random.default_rng(streams[-1]),
            latent_scales=latent_scales,
            needs_rescreen_fn=lambda: any(w.pending_restart for w in self.walkers),
            on_reinit_all=self._reinit_all_walkers,
            on_resolve_pending=self.resolve_pending_restarts,
            active_means_fn=lambda: self._other_active_means(-1),
        )
        self.walkers = [
            CMAWalker(
                i,
                dim,
                cfg,
                streams[2 * i],
                streams[2 * i + 1],
                init_pool=self.screener.pool,
                seed_queue=self.screener.seed_queue,
                popped_seeds=self.screener.popped_seeds_buffer,
                converged_summits=self.screener.converged_summits_buffer,
                latent_scales=self.screener.latent_scales,
                active_means_fn=self._other_active_means,
            )
            for i in range(cfg.n_populations)
        ]
        self.batch_size = sum(w.popsize for w in self.walkers)
        self._slices: list[tuple[int, int]] = []

    def _other_active_means(self, exclude_walker_id: int) -> list[np.ndarray]:
        """Return distribution means of currently climbing sibling walkers."""
        return [
            w.mean
            for w in self.walkers
            if w.walker_id != exclude_walker_id
            and w.steps_since_restart > 0
            and not w.pending_restart
        ]

    def _reinit_all_walkers(self) -> None:
        """Reset all walkers from the freshly populated Stage 1 seed queue."""
        for w in self.walkers:
            w.reset_from_queue()

    def resolve_pending_restarts(self) -> None:
        """Finalize any deferred walker restarts using the current seed queue."""
        for w in self.walkers:
            w.complete_pending_restart()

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
        for w, (s, e) in zip(self.walkers, self._slices, strict=True):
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
        for w, (s, e) in zip(self.walkers, self._slices, strict=True):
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
        self.screener: PoolScreener | None = None
        self._rng = np.random.default_rng(seed)

    def resample_batch(
        self, z_batch: np.ndarray, duplicate_indices: list[int]
    ) -> np.ndarray:
        """Return *z_batch* unchanged."""
        return z_batch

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
    name: str,
    dim: int,
    cfg: CMAConfig,
    seed: int,
    latent_scales: np.ndarray | None = None,
) -> MultiCMA | NaiveSolver:
    """Construct ``MultiCMA`` (``'pycma'``) or ``NaiveSolver`` (``'naive'``)."""
    if name == "pycma":
        return MultiCMA(dim=dim, cfg=cfg, seed=seed, latent_scales=latent_scales)
    if name == "naive":
        return NaiveSolver(dim=dim, batch_size=cfg.batch_size, seed=seed)
    raise ValueError(f"Unknown solver {name!r}; expected 'pycma' or 'naive'")
