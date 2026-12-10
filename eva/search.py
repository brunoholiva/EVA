"""Two-stage EVA search loop: Stage 1 unlabeled screen -> Stage 2 multi-population CMA-ES."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eva.config import CMAConfig
from eva.oracle import Oracle
from eva.solvers import PoolScreener, Solver, spaced_indices
from eva.tracking import CandidateStore, RunTracker

_MAX_STEP_MULTIPLIER = 20
_SCREEN_CHUNK_SIZE = 256


def _select_spaced_seeds(
    z_scored: Sequence[np.ndarray],
    p_scored: Sequence[float],
    min_dist: float,
    prior_seeds: Sequence[np.ndarray] | None = None,
    latent_scales: np.ndarray | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Rank Stage 1 molecules by descending ``P(active)`` and space by latent L2 distance."""
    if not z_scored:
        return []
    z_arr = np.asarray(z_scored, dtype=np.float64)
    p_arr = np.asarray(p_scored, dtype=np.float64)
    if latent_scales is not None:
        scales = np.asarray(latent_scales, dtype=np.float64)
        z_metric = z_arr * scales
        prior_metric: Sequence[np.ndarray] | np.ndarray | None = (
            np.asarray(prior_seeds, dtype=np.float64) * scales if prior_seeds else None
        )
    else:
        z_metric = z_arr
        prior_metric = prior_seeds
    chosen = spaced_indices(z_metric, p_arr, min_dist, prior_z=prior_metric)
    return [(z_arr[int(i)], float(p_arr[int(i)])) for i in chosen]


def _run_stage1_screen(
    screener: PoolScreener | None,
    decode_fn: Callable[[np.ndarray], list[str | None]],
    oracle: Oracle,
    tracker: RunTracker,
    *,
    screen_budget: int,
    screen_min_dist: float,
    reinit_all: bool = True,
) -> None:
    """Screen unlabeled pool points and populate or refill the screener's seed queue."""
    if screener is None or screen_budget <= 0:
        return

    remaining_total = tracker.oracle_budget - tracker.oracle_calls
    if remaining_total <= 0:
        return
    n_screen = min(screen_budget, remaining_total)
    z_screen = screener.sample_screen_batch(n_screen)
    if len(z_screen) == 0:
        return

    scored_z: list[np.ndarray] = []
    scored_p: list[float] = []
    wave_target = tracker.oracle_calls + n_screen

    for start in range(0, len(z_screen), _SCREEN_CHUNK_SIZE):
        remaining = min(
            tracker.oracle_budget - tracker.oracle_calls,
            wave_target - tracker.oracle_calls,
        )
        if remaining <= 0:
            break
        z_sub = z_screen[start : start + _SCREEN_CHUNK_SIZE]
        canonical_sub = decode_fn(z_sub)
        capped = oracle.score_capped(canonical_sub, remaining)
        prev_calls = tracker.oracle_calls

        for j, included in enumerate(capped.included_mask):
            if not included:
                continue
            smi = capped.canonical[j]
            charged = bool(capped.oracle_mask[j])
            pa = float(capped.p_active[j]) if charged else float("nan")
            tracker.record_attempt(
                smi,
                charged=charged,
                p_active=pa,
                walker_id=-1,
                step=-1,
                is_screen=True,
            )
            if charged:
                scored_z.append(z_sub[j])
                scored_p.append(pa)

        tracker.update_progress(
            prev_calls,
            stage="screen",
            best=f"{tracker.store.best_p_active:.3f}",
            h60=tracker.store.n_hits_06,
            scaff60=tracker.store.unique_scaffolds_06,
        )

    if scored_z:
        screener.record_screen_observations(
            np.asarray(scored_z, dtype=np.float64),
            np.asarray(scored_p, dtype=np.float64),
        )

    prior_taboo: list[np.ndarray] | None = None
    n_prior = 0
    if not reinit_all:
        unpopped = screener.unpopped_seeds
        if unpopped:
            scored_z = [z for z, _ in unpopped] + scored_z
            scored_p = [p for _, p in unpopped] + scored_p
        prior_taboo = screener.taboo_points
        n_prior = len(screener.popped_seeds)

    queue = _select_spaced_seeds(
        scored_z,
        scored_p,
        screen_min_dist,
        prior_seeds=prior_taboo,
        latent_scales=screener.latent_scales,
    )
    tracker.screen_waves += 1
    if queue:
        screener.set_seed_queue(queue, reinit_all=reinit_all)
        tracker.screen_seeds_queued = n_prior + len(queue)
    elif not reinit_all:
        screener.resolve_pending_restarts()
        tracker.screen_seeds_queued = max(tracker.screen_seeds_queued, n_prior)


def _resample_duplicates(
    solver: Solver,
    z: np.ndarray,
    canonical: list[str | None],
    seen: set[str],
    decode_fn: Callable[[np.ndarray], list[str | None]],
    n_rounds: int,
) -> None:
    """Resample latent points decoding to seen or in-batch duplicate SMILES in place."""
    if n_rounds <= 0:
        return
    for _ in range(n_rounds):
        batch_seen: set[str] = set()
        dup_indices: list[int] = []
        for i, smi in enumerate(canonical):
            if smi is None:
                continue
            if smi in seen or smi in batch_seen:
                dup_indices.append(i)
            else:
                batch_seen.add(smi)
        if not dup_indices:
            break
        solver.resample_batch(z, dup_indices)
        new_sub = decode_fn(z[dup_indices])
        for orig_i, new_smi in zip(dup_indices, new_sub, strict=True):
            canonical[orig_i] = new_smi


def run_search(
    *,
    solver: Solver,
    decode_fn: Callable[[np.ndarray], list[str | None]],
    oracle: Oracle,
    output_dir: Path,
    solver_name: str,
    seed: int,
    oracle_budget: int,
    cma_cfg: CMAConfig | None = None,
    hit_threshold: float = 0.5,
    resample_duplicates: int | None = None,
    screen_budget: int | None = None,
    rescreen_budget: int | None = None,
    screen_min_dist: float | None = None,
    seed_min_score: float | None = None,
    train_fps: Sequence[Any] | None = None,
    save_all: bool = False,
    show_progress: bool = True,
) -> tuple[dict[str, Any], CandidateStore]:
    """Execute Stage 1 screening (optional) followed by ``ask -> decode -> score -> tell``."""
    n_resample = (
        resample_duplicates
        if resample_duplicates is not None
        else (cma_cfg.resample_duplicates if cma_cfg is not None else 0)
    )
    s1_budget = (
        screen_budget
        if screen_budget is not None
        else (cma_cfg.screen_budget if cma_cfg is not None else 0)
    )
    s1_rescreen = (
        rescreen_budget
        if rescreen_budget is not None
        else (cma_cfg.rescreen_budget if cma_cfg is not None else 0)
    )
    s1_min_dist = (
        screen_min_dist
        if screen_min_dist is not None
        else (cma_cfg.screen_min_dist if cma_cfg is not None else 5.0)
    )
    s1_min_score = (
        seed_min_score
        if seed_min_score is not None
        else (cma_cfg.seed_min_score if cma_cfg is not None else 0.0)
    )

    min_steps = max(1, int(np.ceil(oracle_budget / max(1, solver.batch_size))))
    max_steps = max(1000, _MAX_STEP_MULTIPLIER * min_steps)
    screener = solver.screener

    step = 0
    with RunTracker(
        output_dir,
        solver_name=solver_name,
        seed=seed,
        oracle_budget=oracle_budget,
        hit_threshold=hit_threshold,
        walker_ids=[ws.walker_id for ws in solver.walker_states()],
        train_fps=train_fps,
        save_all=save_all,
        show_progress=show_progress,
    ) as tracker:
        _run_stage1_screen(
            screener,
            decode_fn,
            oracle,
            tracker,
            screen_budget=s1_budget,
            screen_min_dist=s1_min_dist,
        )

        refill_budget = s1_rescreen if s1_rescreen > 0 else s1_budget
        while tracker.oracle_calls < oracle_budget and step < max_steps:
            if (
                screener is not None
                and s1_min_score > 0.0
                and refill_budget > 0
                and screener.needs_rescreen
            ):
                rem_rescreen = oracle_budget - tracker.oracle_calls
                if rem_rescreen >= 2 * refill_budget and screener.has_unscreened_pool:
                    _run_stage1_screen(
                        screener,
                        decode_fn,
                        oracle,
                        tracker,
                        screen_budget=refill_budget,
                        screen_min_dist=s1_min_dist,
                        reinit_all=False,
                    )
                    if tracker.oracle_calls >= oracle_budget:
                        break
                else:
                    screener.resolve_pending_restarts()

            z, walker_ids = solver.ask()
            canonical = decode_fn(z)
            _resample_duplicates(
                solver, z, canonical, oracle.seen, decode_fn, n_resample
            )

            remaining = oracle_budget - tracker.oracle_calls
            capped = oracle.score_capped(canonical, remaining)
            if not capped.has_excluded:
                solver.tell(z, capped.objectives, novel_mask=capped.oracle_mask)

            prev_calls = tracker.oracle_calls
            for i, included in enumerate(capped.included_mask):
                if not included:
                    continue
                smi = capped.canonical[i]
                charged = bool(capped.oracle_mask[i])
                pa = float(capped.p_active[i]) if charged else float("nan")
                tracker.record_attempt(
                    smi,
                    charged=charged,
                    p_active=pa,
                    walker_id=int(walker_ids[i]),
                    step=step,
                )

            assert tracker.oracle_calls - prev_calls == capped.n_oracle_calls

            st = solver.stats()
            tracker.log_curve(step, st)
            tracker.update_progress(
                prev_calls,
                best=f"{tracker.store.best_p_active:.3f}",
                h60=tracker.store.n_hits_06,
                scaff60=tracker.store.unique_scaffolds_06,
                val=f"{tracker.validity:.0%}",
                sig=f"{st.sigma_mean:.2f}",
                rst=st.restarts,
            )
            step += 1

        stopped_on = (
            "oracle_budget" if tracker.oracle_calls >= oracle_budget else "max_steps"
        )
        summary = tracker.finalize(
            steps=step,
            stopped_on=stopped_on,
            walker_states=solver.walker_states(),
            solver_stats=solver.stats(),
        )
    return summary, tracker.store
