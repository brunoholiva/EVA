"""Candidate storage, per-step CSV logging, progress display, and run summaries."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import pandas as pd
from tqdm import tqdm

from eva.chemistry import circle_metrics, generic_scaffold
from eva.solvers import SolverStats, WalkerState

CANDIDATE_COLUMNS = [
    "rank",
    "canonical_smiles",
    "p_active",
    "generic_scaffold",
    "walker_id",
    "step",
    "oracle_call",
]

CURVE_COLUMNS = [
    "solver",
    "seed",
    "step",
    "elapsed_s",
    "attempts",
    "oracle_calls",
    "duplicate_attempts",
    "invalid_attempts",
    "validity",
    "best_p_active",
    "n_hits_05",
    "n_hits_06",
    "n_hits_08",
    "unique_scaffolds_06",
    "walker_spread",
    "mean_norm_mean",
    "sigma_mean",
    "sigma_min",
    "axis_ratio_max",
    "restarts",
]

WALKER_COLUMNS = [
    "walker_id",
    "popsize",
    "steps",
    "attempts",
    "oracle_calls",
    "duplicate_attempts",
    "invalid_attempts",
    "duplicate_rate",
    "best_p_active",
    "n_hits_05",
    "n_hits_06",
    "n_hits_08",
    "hit_share_06",
    "unique_scaffolds_06",
    "mean_norm",
    "sigma",
    "axis_ratio",
    "restarts",
    "steps_since_restart",
]

ATTEMPT_COLUMNS = [
    "solver",
    "seed",
    "step",
    "attempt",
    "walker_id",
    "canonical_smiles",
    "valid",
    "duplicate",
    "oracle_called",
    "p_active",
]


@dataclass
class _ActivityCounters:
    """Shared ``P(active)`` threshold counters for global store and per-walker stats."""

    best_p_active: float = 0.0
    n_hits_05: int = 0
    n_hits_06: int = 0
    n_hits_08: int = 0

    def record_score(self, p_active: float) -> None:
        """Update running maximum and ``0.5 / 0.6 / 0.8`` hit buckets."""
        pa = float(p_active)
        if pa > self.best_p_active:
            self.best_p_active = pa
        if pa >= 0.5:
            self.n_hits_05 += 1
        if pa >= 0.6:
            self.n_hits_06 += 1
        if pa >= 0.8:
            self.n_hits_08 += 1


@dataclass
class WalkerCounters(_ActivityCounters):
    """Per-walker evaluation counters accumulated during a search run."""

    attempts: int = 0
    oracle_calls: int = 0
    duplicate_attempts: int = 0
    invalid_attempts: int = 0
    scaffolds_06: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Candidate:
    """Unique hit stored when ``P(active) >= hit_threshold``."""

    canonical_smiles: str
    p_active: float
    generic_scaffold: str
    walker_id: int
    step: int
    oracle_call: int


class CandidateStore(_ActivityCounters):
    """Accumulates unique hits and tracks generic Murcko scaffold diversity."""

    def __init__(self, hit_threshold: float = 0.5) -> None:
        super().__init__()
        self.hit_threshold = hit_threshold
        self._seen: set[str] = set()
        self._hits: dict[str, Candidate] = {}
        self.hits_06: list[tuple[str, float, int]] = []
        self._scaffolds_06: Counter[str] = Counter()

    def __len__(self) -> int:
        """Return the number of saved candidates."""
        return len(self._hits)

    @property
    def unique_scaffolds_06(self) -> int:
        """Unique generic scaffolds among ``P >= 0.6`` molecules."""
        return len(self._scaffolds_06)

    @property
    def largest_scaffold_frac_06(self) -> float:
        """Share of ``P >= 0.6`` hits in the single largest scaffold cluster."""
        if self.n_hits_06 == 0 or not self._scaffolds_06:
            return 0.0
        return float(self._scaffolds_06.most_common(1)[0][1] / self.n_hits_06)

    def add(
        self,
        smiles: str,
        p_active: float,
        walker_id: int,
        step: int,
        oracle_call: int,
    ) -> str | None:
        """Record one first-seen valid oracle-scored molecule; return scaffold if computed."""
        if smiles in self._seen:
            return None
        self._seen.add(smiles)
        self.record_score(p_active)

        keep = p_active >= self.hit_threshold
        in_06 = p_active >= 0.6
        if not keep and not in_06:
            return None

        scaff = generic_scaffold(smiles)
        if in_06:
            self.hits_06.append((smiles, float(p_active), int(oracle_call)))
            self._scaffolds_06[scaff] += 1
        if keep:
            self._hits[smiles] = Candidate(
                canonical_smiles=smiles,
                p_active=float(p_active),
                generic_scaffold=scaff,
                walker_id=int(walker_id),
                step=int(step),
                oracle_call=int(oracle_call),
            )
        return scaff

    def ranked(self, top_n: int | None = None) -> list[Candidate]:
        """Return hits sorted descending by ``p_active``."""
        ordered = sorted(
            self._hits.values(), key=lambda c: (-c.p_active, c.oracle_call)
        )
        return ordered[:top_n] if top_n is not None else ordered

    def to_dataframe(self) -> pd.DataFrame:
        """Export ranked hits as a DataFrame."""
        items = self.ranked()
        if not items:
            return pd.DataFrame(columns=CANDIDATE_COLUMNS)
        rows = [
            {
                "rank": i,
                "canonical_smiles": c.canonical_smiles,
                "p_active": c.p_active,
                "generic_scaffold": c.generic_scaffold,
                "walker_id": c.walker_id,
                "step": c.step,
                "oracle_call": c.oracle_call,
            }
            for i, c in enumerate(items, start=1)
        ]
        return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


class RunTracker:
    """Unified attempt/curve/candidate/summary logger shared by EVA and external baselines.

    Supports context-manager usage (``with RunTracker(...) as tracker:``) so open
    CSV streams and progress bars are guaranteed to close cleanly on interruption.
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        solver_name: str,
        seed: int,
        oracle_budget: int,
        hit_threshold: float = 0.5,
        walker_ids: list[int] | None = None,
        train_fps: Sequence[Any] | None = None,
        save_all: bool = False,
        show_progress: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.solver_name = solver_name
        self.seed = int(seed)
        self.oracle_budget = int(oracle_budget)
        self.hit_threshold = float(hit_threshold)
        self.train_fps = train_fps
        self.save_all = bool(save_all)

        self.store = CandidateStore(hit_threshold=self.hit_threshold)
        self.walker_stats: dict[int, WalkerCounters] = {
            wid: WalkerCounters() for wid in (walker_ids or [])
        }
        self.attempts = 0
        self.oracle_calls = 0
        self.dup_attempts = 0
        self.inv_attempts = 0
        self.screen_calls = 0
        self.screen_waves = 0
        self.screen_seeds_queued = 0
        self._t0 = time.time()

        self._f_curve = (self.output_dir / "curve.csv").open("w", newline="")
        self._w_curve = csv.writer(self._f_curve)
        self._w_curve.writerow(CURVE_COLUMNS)

        self._f_all = (
            (self.output_dir / "all_evaluations.csv").open("w", newline="")
            if self.save_all
            else None
        )
        self._w_all = None
        if self._f_all is not None:
            self._w_all = csv.writer(self._f_all)
            self._w_all.writerow(ATTEMPT_COLUMNS)

        self._pbar = tqdm(
            total=self.oracle_budget,
            desc=f"{self.solver_name} (seed {self.seed})",
            unit="mol",
            dynamic_ncols=True,
            disable=not show_progress,
        )

    def __enter__(self) -> RunTracker:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close open streams and progress bar on exit."""
        self.close()

    @property
    def validity(self) -> float:
        """Fraction of decoded/proposed attempts yielding valid SMILES."""
        return (
            (self.attempts - self.inv_attempts) / self.attempts
            if self.attempts
            else 0.0
        )

    def record_attempt(
        self,
        smiles: str | None,
        *,
        charged: bool,
        p_active: float,
        walker_id: int,
        step: int,
        is_screen: bool = False,
    ) -> None:
        """Record one evaluated molecule attempt and update global/walker counters."""
        valid = smiles is not None
        dup = valid and not charged
        pa = float(p_active) if charged else float("nan")

        if self._w_all is not None:
            self._w_all.writerow(
                [
                    self.solver_name,
                    self.seed,
                    step,
                    self.attempts,
                    walker_id,
                    smiles,
                    valid,
                    dup,
                    charged,
                    pa,
                ]
            )

        ws = self.walker_stats.get(walker_id)
        self.attempts += 1
        if ws is not None:
            ws.attempts += 1

        if not valid:
            self.inv_attempts += 1
            if ws is not None:
                ws.invalid_attempts += 1
        elif dup:
            self.dup_attempts += 1
            if ws is not None:
                ws.duplicate_attempts += 1
        else:
            self.oracle_calls += 1
            if is_screen:
                self.screen_calls += 1
            assert smiles is not None
            scaff = self.store.add(smiles, pa, walker_id, step, self.oracle_calls)
            if ws is not None:
                ws.oracle_calls += 1
                ws.record_score(pa)
                if pa >= 0.6 and scaff is not None:
                    ws.scaffolds_06.add(scaff)

    def log_curve(self, step: int, stats: SolverStats | None = None) -> None:
        """Append one per-step row to ``curve.csv`` and flush active CSV streams."""
        st = stats if stats is not None else SolverStats()
        elapsed = time.time() - self._t0
        self._w_curve.writerow(
            [
                self.solver_name,
                self.seed,
                step,
                elapsed,
                self.attempts,
                self.oracle_calls,
                self.dup_attempts,
                self.inv_attempts,
                self.validity,
                self.store.best_p_active,
                self.store.n_hits_05,
                self.store.n_hits_06,
                self.store.n_hits_08,
                self.store.unique_scaffolds_06,
                st.walker_spread,
                st.mean_norm_mean,
                st.sigma_mean,
                st.sigma_min,
                st.axis_ratio_max,
                st.restarts,
            ]
        )
        self._f_curve.flush()
        if self._f_all is not None:
            self._f_all.flush()

    def update_progress(self, prev_calls: int, **postfix: Any) -> None:
        """Advance the progress bar by newly charged oracle calls."""
        delta = min(self.oracle_calls, self.oracle_budget) - min(
            prev_calls, self.oracle_budget
        )
        if delta > 0:
            self._pbar.update(delta)
        if postfix:
            self._pbar.set_postfix(**postfix)

    def close(self) -> None:
        """Close open file handles and progress bar without writing ``summary.json``."""
        self._pbar.close()
        if not self._f_curve.closed:
            self._f_curve.close()
        if self._f_all is not None and not self._f_all.closed:
            self._f_all.close()

    def finalize(
        self,
        *,
        steps: int,
        stopped_on: str,
        walker_states: list[WalkerState] | None = None,
        solver_stats: SolverStats | None = None,
    ) -> dict[str, Any]:
        """Close streams and write ``candidates.csv``, ``walkers.csv``, and ``summary.json``."""
        self.close()
        self.store.to_dataframe().to_csv(
            self.output_dir / "candidates.csv", index=False
        )

        walker_rows = []
        for wst in walker_states or []:
            cnt = self.walker_stats.get(wst.walker_id, WalkerCounters())
            dup_rate = cnt.duplicate_attempts / cnt.attempts if cnt.attempts else 0.0
            share_06 = (
                cnt.n_hits_06 / self.store.n_hits_06 if self.store.n_hits_06 else 0.0
            )
            walker_rows.append(
                {
                    "walker_id": wst.walker_id,
                    "popsize": wst.popsize,
                    "steps": wst.steps,
                    "attempts": cnt.attempts,
                    "oracle_calls": cnt.oracle_calls,
                    "duplicate_attempts": cnt.duplicate_attempts,
                    "invalid_attempts": cnt.invalid_attempts,
                    "duplicate_rate": dup_rate,
                    "best_p_active": cnt.best_p_active,
                    "n_hits_05": cnt.n_hits_05,
                    "n_hits_06": cnt.n_hits_06,
                    "n_hits_08": cnt.n_hits_08,
                    "hit_share_06": share_06,
                    "unique_scaffolds_06": len(cnt.scaffolds_06),
                    "mean_norm": wst.mean_norm,
                    "sigma": wst.sigma,
                    "axis_ratio": wst.axis_ratio,
                    "restarts": wst.restarts,
                    "steps_since_restart": wst.steps_since_restart,
                }
            )
        pd.DataFrame(walker_rows, columns=WALKER_COLUMNS).to_csv(
            self.output_dir / "walkers.csv", index=False
        )

        st = solver_stats if solver_stats is not None else SolverStats()
        cm = circle_metrics(
            self.store.hits_06,
            oracle_budget=self.oracle_budget,
            train_fps=self.train_fps,
        )
        summary: dict[str, Any] = {
            "solver": self.solver_name,
            "seed": self.seed,
            "oracle_budget": self.oracle_budget,
            "steps": steps,
            "attempts": self.attempts,
            "oracle_calls": self.oracle_calls,
            "duplicate_attempts": self.dup_attempts,
            "invalid_attempts": self.inv_attempts,
            "validity": self.validity,
            "best_p_active": self.store.best_p_active,
            "n_candidates_saved": len(self.store),
            "n_hits_05": self.store.n_hits_05,
            "n_hits_06": self.store.n_hits_06,
            "n_hits_08": self.store.n_hits_08,
            "n_novel_hits_06": cm.n_novel_hits,
            "unique_scaffolds_06": self.store.unique_scaffolds_06,
            "largest_scaffold_frac_06": self.store.largest_scaffold_frac_06,
            "novel_circles_06": cm.novel_circles,
            "novel_circles_08": cm.novel_circles_08,
            "n_circles_06": cm.n_circles,
            "n_circles_max_06": cm.n_circles_max,
            "n_walkers": len(walker_rows),
            "active_walkers_06": sum(1 for r in walker_rows if r["n_hits_06"] > 0),
            "top_walker_share_06": max(
                (r["hit_share_06"] for r in walker_rows), default=0.0
            ),
            "walkers_restarted": sum(1 for r in walker_rows if r["restarts"] > 0),
            "walker_spread": st.walker_spread,
            "mean_norm_mean": st.mean_norm_mean,
            "sigma_mean": st.sigma_mean,
            "sigma_min": st.sigma_min,
            "axis_ratio_max": st.axis_ratio_max,
            "restarts": st.restarts,
            "screen_calls": self.screen_calls,
            "screen_waves": self.screen_waves,
            "screen_seeds_queued": self.screen_seeds_queued,
            "stopped_on": stopped_on,
            "elapsed_s": time.time() - self._t0,
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def print_summary(
    summary: dict[str, Any], store: CandidateStore, out_dir: Path
) -> None:
    """Print a concise plain-text summary after a run completes."""
    print(
        f"\n[{summary['solver']} seed={summary['seed']}] "
        f"oracle={summary['oracle_calls']:,} ({summary['attempts']:,} attempts, "
        f"valid={summary['validity']:.1%}, {summary['elapsed_s']:.1f}s) -> {out_dir}"
    )
    print(
        f"  best={summary['best_p_active']:.4f} | "
        f"hits>=0.5: {summary['n_hits_05']:,} | "
        f"hits>=0.6: {summary['n_hits_06']:,} | "
        f"hits>=0.8: {summary['n_hits_08']:,} | "
        f"scaffolds>=0.6: {summary['unique_scaffolds_06']:,} "
        f"(max cluster {summary['largest_scaffold_frac_06']:.1%})"
    )
    print(
        f"  diversity (P>=0.6, d>0.75): "
        f"novel_circles={summary['novel_circles_06']:,} "
        f"(P>=0.8: {summary['novel_circles_08']:,}, "
        f"novel hits: {summary['n_novel_hits_06']:,}) | "
        f"all_circles={summary['n_circles_max_06']:,} "
        f"(greedy: {summary['n_circles_06']:,})"
    )
    if summary["n_walkers"] > 0:
        print(
            f"  walkers: {summary['active_walkers_06']}/{summary['n_walkers']} "
            f"active (hits>=0.6), top share={summary['top_walker_share_06']:.1%}, "
            f"restarts={summary['restarts']} "
            f"({summary['walkers_restarted']}/{summary['n_walkers']} walkers), "
            f"||mean||={summary['mean_norm_mean']:.2f}"
        )
    for rank, c in enumerate(store.ranked(top_n=5), start=1):
        print(
            f"  #{rank} P={c.p_active:.4f} [w{c.walker_id} @{c.oracle_call:,}] "
            f"{c.canonical_smiles}  (scaffold: {c.generic_scaffold})"
        )
