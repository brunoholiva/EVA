"""Two-stage EVA search loop: Stage 1 unlabeled screen -> Stage 2 multi-population CMA-ES."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eva.oracle import Oracle, cap_novel_batch
from eva.solvers import Solver
from eva.tracking import CandidateStore, RunTracker

_MAX_STEP_MULTIPLIER = 20
_SCREEN_CHUNK_SIZE = 256


def _select_spaced_seeds(
    z_scored: list[np.ndarray],
    p_scored: list[float],
    min_dist: float,
) -> list[tuple[np.ndarray, float]]:
    """Rank Stage 1 molecules by descending ``P(active)`` and space by latent L2 distance."""
    if not z_scored:
        return []
    z_arr = np.asarray(z_scored, dtype=np.float64)
    p_arr = np.asarray(p_scored, dtype=np.float64)
    order = np.argsort(-p_arr)
    if min_dist <= 0.0:
        return [(z_arr[int(i)], float(p_arr[int(i)])) for i in order]

    # Use ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b via BLAS dgemv to avoid (n_acc, d) copies
    min_d2 = float(min_dist) ** 2
    sq_norms = np.einsum("ij,ij->i", z_arr, z_arr)
    accepted = np.empty_like(z_arr)
    accepted_sq = np.empty(len(z_arr), dtype=np.float64)
    n_acc = 0
    queue: list[tuple[np.ndarray, float]] = []
    for idx in order:
        i = int(idx)
        zi = z_arr[i]
        zi_sq = sq_norms[i]
        if (
            n_acc == 0
            or float(
                np.min(accepted_sq[:n_acc] + zi_sq - 2.0 * (accepted[:n_acc] @ zi))
            )
            >= min_d2
        ):
            accepted[n_acc] = zi
            accepted_sq[n_acc] = zi_sq
            n_acc += 1
            queue.append((zi, float(p_arr[i])))
    return queue


def _run_stage1_screen(
    solver: Solver,
    decode_fn: Callable[[np.ndarray], list[str | None]],
    oracle: Oracle,
    tracker: RunTracker,
    *,
    screen_budget: int,
    screen_min_dist: float,
) -> None:
    """Screen unlabeled pool points and populate the solver's latent-spaced seed queue."""
    if (
        screen_budget <= 0
        or not hasattr(solver, "sample_screen_batch")
        or not hasattr(solver, "set_seed_queue")
    ):
        return

    n_screen = min(screen_budget, tracker.oracle_budget)
    z_screen = solver.sample_screen_batch(n_screen)
    scored_z: list[np.ndarray] = []
    scored_p: list[float] = []

    for start in range(0, len(z_screen), _SCREEN_CHUNK_SIZE):
        remaining = tracker.oracle_budget - tracker.oracle_calls
        if remaining <= 0:
            break
        z_sub = z_screen[start : start + _SCREEN_CHUNK_SIZE]
        canonical_sub = decode_fn(z_sub)
        capped_sub, included_mask, _ = cap_novel_batch(
            canonical_sub, oracle.seen, remaining
        )
        batch = oracle.score(capped_sub)
        prev_calls = tracker.oracle_calls

        oracle_pos = 0
        for j, included in enumerate(included_mask):
            if not included:
                continue
            smi = batch.canonical[oracle_pos]
            charged = bool(batch.oracle_mask[oracle_pos])
            pa = float(batch.p_active[oracle_pos]) if charged else float("nan")
            oracle_pos += 1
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

    queue = _select_spaced_seeds(scored_z, scored_p, screen_min_dist)
    if queue:
        solver.set_seed_queue(queue)
        tracker.screen_seeds_queued = len(queue)


def _resample_duplicates(
    solver: Solver,
    z: np.ndarray,
    canonical: list[str | None],
    seen: set[str],
    decode_fn: Callable[[np.ndarray], list[str | None]],
    n_rounds: int,
) -> None:
    """Resample latent points decoding to seen or in-batch duplicate SMILES in place."""
    if n_rounds <= 0 or not hasattr(solver, "resample_batch"):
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
        for orig_i, new_smi in zip(dup_indices, new_sub):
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
    hit_threshold: float = 0.5,
    resample_duplicates: int = 0,
    screen_budget: int = 0,
    screen_min_dist: float = 5.0,
    train_fps: Sequence[Any] | None = None,
    save_all: bool = False,
    show_progress: bool = True,
) -> tuple[dict[str, Any], CandidateStore]:
    """Execute Stage 1 screening (optional) followed by ``ask -> decode -> score -> tell``."""
    min_steps = max(1, int(np.ceil(oracle_budget / max(1, solver.batch_size))))
    max_steps = max(1000, _MAX_STEP_MULTIPLIER * min_steps)

    tracker = RunTracker(
        output_dir,
        solver_name=solver_name,
        seed=seed,
        oracle_budget=oracle_budget,
        hit_threshold=hit_threshold,
        walker_ids=[ws.walker_id for ws in solver.walker_states()],
        train_fps=train_fps,
        save_all=save_all,
        show_progress=show_progress,
    )

    step = 0
    try:
        _run_stage1_screen(
            solver,
            decode_fn,
            oracle,
            tracker,
            screen_budget=screen_budget,
            screen_min_dist=screen_min_dist,
        )

        while tracker.oracle_calls < oracle_budget and step < max_steps:
            z, walker_ids = solver.ask()
            canonical = decode_fn(z)
            _resample_duplicates(
                solver, z, canonical, oracle.seen, decode_fn, resample_duplicates
            )

            remaining = oracle_budget - tracker.oracle_calls
            capped, included_mask, hit_cap = cap_novel_batch(
                canonical, oracle.seen, remaining
            )
            batch = oracle.score(capped)
            if not hit_cap:
                solver.tell(z, batch.objectives, novel_mask=batch.oracle_mask)

            prev_calls = tracker.oracle_calls
            oracle_pos = 0
            for i, included in enumerate(included_mask):
                if not included:
                    continue
                smi = batch.canonical[oracle_pos]
                charged = bool(batch.oracle_mask[oracle_pos])
                pa = float(batch.p_active[oracle_pos]) if charged else float("nan")
                oracle_pos += 1
                tracker.record_attempt(
                    smi,
                    charged=charged,
                    p_active=pa,
                    walker_id=int(walker_ids[i]),
                    step=step,
                )

            assert tracker.oracle_calls - prev_calls == batch.n_oracle_calls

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
    except BaseException:
        tracker.close()
        raise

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
