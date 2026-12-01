"""100k Random ChEMBL Virtual Screening baseline scored by EVA's exact Oracle.

Samples ``oracle_budget`` unique molecules per seed from GuacaMol (ChEMBL 24,
``katielink/GuacaMol`` ``guacamol_v1_train.smiles``) with strict 0% overlap
against the GNEtolC oracle training set, scores them through EVA's exact
``MinimolFeaturizer`` + ``TabPFN`` ``Oracle``, and saves standard EVA outputs
(``candidates.csv``, ``curve.csv``, ``walkers.csv``, ``summary.json``,
``config.json``) compatible with ``scripts/evaluate.py``.

Usage::

    uv run python scripts/run_chembl_screen.py --seeds 1,2,3 --oracle-budget 100000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eva.chemistry import (  # noqa: E402
    canonicalize_smiles,
    load_forbidden_smiles,
    load_guacamol_smiles,
    load_training_active_fps,
)
from eva.oracle import Oracle  # noqa: E402
from eva.server import OracleSession  # noqa: E402
from eva.tracking import print_summary  # noqa: E402


def run_chembl_screen_seed(
    *,
    chembl_lines: list[str],
    forbidden: set[str],
    out_dir: Path,
    run_name: str,
    seed: int,
    oracle_budget: int,
    oracle: Oracle | None = None,
    featurizer=None,
    predict_fn=None,
    train_fps=None,
    batch_size: int = 512,
    hit_threshold: float = 0.5,
    save_all: bool = False,
    show_progress: bool = True,
) -> tuple[dict, OracleSession]:
    """Screen *oracle_budget* unique non-overlapping ChEMBL molecules for one seed."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(chembl_lines))

    if oracle is None:
        if featurizer is None or predict_fn is None:
            raise ValueError("Provide either oracle or both featurizer and predict_fn")
        oracle = Oracle(featurizer, predict_fn)
    session = OracleSession(
        oracle,
        out_dir,
        solver_name=run_name,
        seed=seed,
        oracle_budget=oracle_budget,
        hit_threshold=hit_threshold,
        train_fps=train_fps,
        save_all=save_all,
        show_progress=show_progress,
        extra_config={
            "source_dataset": "katielink/GuacaMol (guacamol_v1_train.smiles)",
            "oracle_overlap_excluded": True,
            "batch_size": batch_size,
        },
    )

    batch: list[str] = []
    seen_local: set[str] = set()
    try:
        for idx in perm:
            if session.budget_exhausted:
                break
            raw = chembl_lines[int(idx)]
            if raw in forbidden:
                continue
            can = canonicalize_smiles(raw)
            if can is None or can in forbidden or can in seen_local:
                continue
            seen_local.add(can)
            batch.append(can)
            if len(batch) >= batch_size:
                session.score_smiles(batch)
                batch = []
        if batch and not session.budget_exhausted:
            session.score_smiles(batch)
        summary = session.finalize()
    except BaseException:
        session.close()
        raise

    return summary, session


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--oracle-budget", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--run-name", type=str, default="chembl_random_screen")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument(
        "--predictor-path",
        type=Path,
        default=Path("data/predictor/tabpfn_minimol.joblib"),
    )
    p.add_argument(
        "--oracle-csv",
        type=Path,
        default=Path("data/predictor/predictor_training_data.csv"),
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--hit-threshold", type=float, default=0.5)
    p.add_argument("--save-all", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run multi-seed 100k Random ChEMBL Virtual Screening baseline."""
    args = _parse_args(argv)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    root = args.output_dir / args.run_name

    pending = [s for s in seeds if not (root / f"seed_{s}" / "summary.json").exists()]
    if not pending:
        print(f"All requested seeds {seeds} already complete under {root}")
        return

    print("1. Loading GNEtolC training SMILES for strict 0% overlap exclusion...")
    forbidden = load_forbidden_smiles(args.oracle_csv)
    train_fps = load_training_active_fps(args.oracle_csv)
    print(
        f"   Excluded SMILES: {len(forbidden):,} ({len(train_fps):,} training actives)"
    )

    print("2. Loading GuacaMol (ChEMBL 24) training SMILES...")
    chembl_lines = load_guacamol_smiles()
    print(f"   Loaded {len(chembl_lines):,} ChEMBL SMILES")

    print(
        f"3. Loading MiniMol + TabPFN oracle ({args.predictor_path}) on {args.device}..."
    )
    base_oracle = Oracle.from_pretrained(args.predictor_path, device=args.device)

    for seed in seeds:
        out_dir = root / f"seed_{seed}"
        if (out_dir / "summary.json").exists():
            print(f"Skipping seed {seed}: {out_dir / 'summary.json'} exists")
            continue
        summary, session = run_chembl_screen_seed(
            chembl_lines=chembl_lines,
            forbidden=forbidden,
            oracle=base_oracle.fresh_copy(),
            train_fps=train_fps,
            out_dir=out_dir,
            run_name=args.run_name,
            seed=seed,
            oracle_budget=args.oracle_budget,
            batch_size=args.batch_size,
            hit_threshold=args.hit_threshold,
            save_all=args.save_all,
        )
        print_summary(summary, session.store, out_dir)


if __name__ == "__main__":
    main()
