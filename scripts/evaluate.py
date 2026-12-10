"""Novelty, #Circles, drug-likeness, and CMA-ES dynamics evaluation for EVA runs.

Usage::

    uv run python scripts/evaluate.py results/29_pca_chembl_screen_cma_dd_minstd
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Descriptors, FilterCatalog
from rdkit.rdBase import DisableLog

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eva.chemistry import (  # noqa: E402
    NOVELTY_SIM_THRESHOLD,
    greedy_circle_indices,
    load_training_active_fps,
    max_circles,
    morgan_generator,
)

_PARALLEL_THRESHOLD = 1000

_MolEval = tuple[bool, Any, float, float, bool, bool, bool]


def _build_filter(kind: FilterCatalog.FilterCatalogParams.FilterCatalogs):
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(kind)
    return FilterCatalog.FilterCatalog(params)


def _eval_mol(
    mol: Chem.Mol | None,
    gen: Any,
    pains_cat: FilterCatalog.FilterCatalog,
    brenk_cat: FilterCatalog.FilterCatalog,
    *,
    serialize_fp: bool = False,
) -> _MolEval:
    """Evaluate Morgan fingerprint, drug-likeness descriptors, and alert flags once."""
    if mol is None:
        return (False, None, 0.0, 0.0, False, False, False)
    fp = gen.GetFingerprint(mol)
    fp_out: Any = fp.ToBinary() if serialize_fp else fp
    qed_val = float(QED.qed(mol))
    logp = float(Descriptors.MolLogP(mol))
    lipinski = bool(
        Descriptors.MolWt(mol) <= 500
        and logp <= 5.0
        and Descriptors.NumHDonors(mol) <= 5
        and Descriptors.NumHAcceptors(mol) <= 10
    )
    return (
        True,
        fp_out,
        qed_val,
        logp,
        lipinski,
        bool(pains_cat.HasMatch(mol)),
        bool(brenk_cat.HasMatch(mol)),
    )


def _eval_mol_chunk(smiles_chunk: list[str]) -> list[_MolEval]:
    """Worker-process chunk evaluator for large candidate sets."""
    DisableLog("rdApp.*")
    gen = morgan_generator()
    pains_cat = _build_filter(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_cat = _build_filter(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return [
        _eval_mol(
            Chem.MolFromSmiles(smi),
            gen,
            pains_cat,
            brenk_cat,
            serialize_fp=True,
        )
        for smi in smiles_chunk
    ]


def _evaluate_smiles(
    smis: list[str],
    gen: Any,
    pains_cat: FilterCatalog.FilterCatalog,
    brenk_cat: FilterCatalog.FilterCatalog,
) -> list[_MolEval]:
    """Evaluate RDKit properties and fingerprints sequentially or in parallel."""
    if len(smis) >= _PARALLEL_THRESHOLD:
        n_workers = min(8, os.cpu_count() or 1)
        chunk_size = max(1, (len(smis) + n_workers - 1) // n_workers)
        chunks = [smis[i : i + chunk_size] for i in range(0, len(smis), chunk_size)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            raw_rows = [row for sub in ex.map(_eval_mol_chunk, chunks) for row in sub]
        return [
            (
                ok,
                DataStructs.ExplicitBitVect(fp_bytes) if ok else None,
                q,
                lp,
                lip,
                pains,
                brenk,
            )
            for ok, fp_bytes, q, lp, lip, pains, brenk in raw_rows
        ]
    return [
        _eval_mol(Chem.MolFromSmiles(smi), gen, pains_cat, brenk_cat) for smi in smis
    ]


def _saved_hit_threshold(seed_dir: Path) -> float:
    """Read ``hit_threshold`` from ``config.json`` if present (default ``0.5``)."""
    for candidate in (seed_dir / "config.json", seed_dir.parent / "config.json"):
        if candidate.exists():
            cfg = json.loads(candidate.read_text())
            if "hit_threshold" in cfg:
                return float(cfg["hit_threshold"])
            if isinstance(cfg.get("run"), dict) and "hit_threshold" in cfg["run"]:
                return float(cfg["run"]["hit_threshold"])
    return 0.5


def evaluate_seed_dir(
    seed_dir: Path,
    train_fps: list,
    gen,
    pains_cat,
    brenk_cat,
    min_p: float = 0.6,
    novel_sim_max: float = NOVELTY_SIM_THRESHOLD,
) -> dict[str, float | int | str]:
    """Compute Novel #Circles, normal #Circles, drug-likeness, and CMA dynamics."""
    saved_thresh = _saved_hit_threshold(seed_dir)
    if min_p < saved_thresh - 1e-12:
        warnings.warn(
            f"min_p={min_p} is below saved hit_threshold={saved_thresh} in {seed_dir}; "
            f"candidates in [{min_p}, {saved_thresh}) were not stored in candidates.csv.",
            RuntimeWarning,
            stacklevel=2,
        )

    summary = json.loads((seed_dir / "summary.json").read_text())
    cands = pd.read_csv(seed_dir / "candidates.csv")
    curve_path = seed_dir / "curve.csv"
    walkers_path = seed_dir / "walkers.csv"
    curve = pd.read_csv(curve_path) if curve_path.exists() else pd.DataFrame()
    walkers = pd.read_csv(walkers_path) if walkers_path.exists() else pd.DataFrame()

    hits = (
        cands[cands["p_active"] >= min_p]
        .sort_values(["p_active", "oracle_call"], ascending=[False, True])
        .reset_index(drop=True)
    )
    smis = hits["canonical_smiles"].tolist()
    pa_raw = hits["p_active"].tolist()
    call_raw = hits["oracle_call"].tolist()
    has_wid = "walker_id" in hits.columns
    wid_raw = hits["walker_id"].tolist() if has_wid else [-1] * len(hits)

    eval_rows = _evaluate_smiles(smis, gen, pains_cat, brenk_cat)

    fps, p_vals, calls, wids, nn_sims, qeds, logps, lip_ok, pains, brenk = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    bulk_sim = DataStructs.BulkTanimotoSimilarity

    for pa, call, wid, row in zip(pa_raw, call_raw, wid_raw, eval_rows, strict=True):
        ok, fp, qed_val, logp, lipinski, is_pains, is_brenk = row
        if not ok or fp is None:
            continue
        fps.append(fp)
        p_vals.append(float(pa))
        calls.append(int(call))
        wids.append(int(wid))
        nn_sims.append(max(bulk_sim(fp, train_fps)) if train_fps else 0.0)
        qeds.append(qed_val)
        logps.append(logp)
        lip_ok.append(lipinski)
        pains.append(is_pains)
        brenk.append(is_brenk)

    novel_fps = [
        fp for fp, sim in zip(fps, nn_sims, strict=True) if sim <= novel_sim_max
    ]
    novel_08_fps = [
        fp
        for fp, sim, pa in zip(fps, nn_sims, p_vals, strict=True)
        if sim <= novel_sim_max and pa >= 0.8
    ]
    novel_15k_fps = [
        fp
        for fp, sim, c in zip(fps, nn_sims, calls, strict=True)
        if sim <= novel_sim_max and c <= 15_000
    ]
    novel_50k_fps = [
        fp
        for fp, sim, c in zip(fps, nn_sims, calls, strict=True)
        if sim <= novel_sim_max and c <= 50_000
    ]

    s1_hits = sum(1 for w in wids if w == -1) if has_wid else len(fps)
    s2_hits = sum(1 for w in wids if w >= 0) if has_wid else 0
    use_cached_06 = bool(np.isclose(min_p, 0.6)) and len(fps) == len(hits)
    use_cached_novel_06 = (
        use_cached_06
        and bool(train_fps)
        and bool(np.isclose(novel_sim_max, NOVELTY_SIM_THRESHOLD))
    )
    nov_circles = (
        int(summary["novel_circles_06"])
        if use_cached_novel_06 and "novel_circles_06" in summary
        else max_circles(novel_fps)
    )
    nov_circles_08 = (
        int(summary["novel_circles_08"])
        if use_cached_novel_06 and "novel_circles_08" in summary
        else max_circles(novel_08_fps)
    )
    all_circles = (
        int(summary["n_circles_max_06"])
        if use_cached_06 and "n_circles_max_06" in summary
        else max_circles(fps)
    )
    all_circles_greedy = (
        int(summary["n_circles_06"])
        if use_cached_06 and "n_circles_06" in summary
        else len(greedy_circle_indices(fps))
    )
    if len(walkers):
        dup_rate = (
            100.0
            * walkers["duplicate_attempts"].sum()
            / max(1, walkers["attempts"].sum())
        )
    else:
        dup_rate = (
            100.0
            * float(summary.get("duplicate_attempts", 0))
            / max(1, int(summary.get("attempts", 0)))
        )
    steps_per_cycle = (
        walkers["steps"].sum() / max(1, walkers["restarts"].sum() + len(walkers))
        if len(walkers)
        else 0.0
    )

    return {
        "seed": seed_dir.name,
        "hits_06": len(fps),
        "novel_hits_06": len(novel_fps),
        "s1_hits": s1_hits,
        "s2_hits": s2_hits,
        "nov_circles": nov_circles,
        "nov_circles_08": nov_circles_08,
        "nov_c15k": max_circles(novel_15k_fps),
        "nov_c50k": max_circles(novel_50k_fps),
        "all_circles": all_circles,
        "all_circles_greedy": all_circles_greedy,
        "qed_med": float(np.median(qeds)) if qeds else 0.0,
        "logp_med": float(np.median(logps)) if logps else 0.0,
        "lip_pct": 100.0 * float(np.mean(lip_ok)) if lip_ok else 0.0,
        "pains_pct": 100.0 * float(np.mean(pains)) if pains else 0.0,
        "brenk_pct": 100.0 * float(np.mean(brenk)) if brenk else 0.0,
        "nn_tr_med": float(np.median(nn_sims)) if nn_sims else 0.0,
        "nn_tr_gt_cut_pct": (
            100.0 * float(np.mean(np.asarray(nn_sims) > novel_sim_max))
            if nn_sims
            else 0.0
        ),
        "restarts": int(summary.get("restarts", 0)),
        "steps_per_cycle": float(steps_per_cycle),
        "dup_rate_pct": float(dup_rate),
        "sigma_med": float(curve["sigma_mean"].median()) if len(curve) else 0.0,
        "axis_ratio_med": (
            float(curve["axis_ratio_max"].median()) if len(curve) else 0.0
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """Evaluate one or more run directories (single seed or ``seed_*`` subdirectories)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs", nargs="+", type=Path, help="Path(s) to results/<run_name>"
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/predictor/predictor_training_data.csv"),
    )
    parser.add_argument("--min-p", type=float, default=0.6)
    parser.add_argument("--novel-sim-max", type=float, default=NOVELTY_SIM_THRESHOLD)
    args = parser.parse_args(argv)

    gen = morgan_generator()
    train_fps = load_training_active_fps(args.train_csv)
    pains_cat = _build_filter(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_cat = _build_filter(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)

    for idx, run_dir in enumerate(args.run_dirs):
        if (run_dir / "summary.json").exists():
            seed_dirs = [run_dir]
        else:
            seed_dirs = sorted(p.parent for p in run_dir.glob("seed_*/summary.json"))
        if not seed_dirs:
            raise SystemExit(f"No completed summary.json found under {run_dir}")

        if len(args.run_dirs) > 1:
            prefix = "\n" if idx > 0 else ""
            print(f"{prefix}=== {run_dir} ===")
        rows = [
            evaluate_seed_dir(
                d,
                train_fps,
                gen,
                pains_cat,
                brenk_cat,
                min_p=args.min_p,
                novel_sim_max=args.novel_sim_max,
            )
            for d in seed_dirs
        ]
        df = pd.DataFrame(rows)
        print(df.round(2).to_string(index=False))
        if len(df) > 1:
            num = df.drop(columns=["seed"]).mean()
            print("\nMean across seeds:")
            print(num.round(2).to_string())


if __name__ == "__main__":
    main()
