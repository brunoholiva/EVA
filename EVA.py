"""CLI entrypoint for EVA: Evolution of Viable Antibiotics.

Usage::

    uv run python EVA.py --config config.toml
    uv run python EVA.py --config config.toml --seeds 1,2,3
    uv run python EVA.py --config config.toml --solver naive --run-name naive_baseline
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from eva.chemistry import load_training_active_fps
from eva.config import VALID_SOLVERS, Config
from eva.oracle import Oracle
from eva.search import run_search
from eva.solvers import build_solver
from eva.tracking import print_summary
from eva.vae import ChemBedVAE


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags."""
    p = argparse.ArgumentParser(
        description="EVA: Multi-Population CMA-ES Antibiotic Search"
    )
    p.add_argument("--config", default="config.toml", help="Path to TOML config")
    p.add_argument("--solver", choices=VALID_SOLVERS, default=None)
    p.add_argument("--oracle-budget", type=int, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    p.add_argument(
        "--save-all",
        action="store_true",
        help="Also stream per-attempt all_evaluations.csv",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load models once and execute single-seed or multi-seed search."""
    args = _parse_args(argv)
    cfg = Config.from_toml(args.config)

    run_cfg = cfg.run
    if args.solver is not None:
        run_cfg = replace(run_cfg, solver=args.solver)
    if args.oracle_budget is not None:
        run_cfg = replace(run_cfg, oracle_budget=args.oracle_budget)
    if args.run_name is not None:
        run_cfg = replace(run_cfg, run_name=args.run_name)
    if args.save_all:
        run_cfg = replace(run_cfg, save_all=True)
    cfg = replace(cfg, run=run_cfg)

    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else None
    )

    print(f"Loading ChemBed VAE ({cfg.models.vae_repo}) on {cfg.models.device}")
    vae = ChemBedVAE(
        repo_id=cfg.models.vae_repo,
        device=cfg.models.device,
        pca_path=cfg.models.pca_path or None,
    )
    space_note = f"PCA: {cfg.models.pca_path}" if cfg.models.pca_path else "raw VAE"
    print(f"Search space: {vae.latent_dim}D ({space_note})")

    print(f"Loading MiniMol + TabPFN oracle ({cfg.models.predictor_path})")
    base_oracle = Oracle.from_pretrained(
        cfg.models.predictor_path, device=cfg.models.device
    )
    train_csv = (
        Path(cfg.models.training_data_path) if cfg.models.training_data_path else None
    )
    train_fps = (
        load_training_active_fps(train_csv)
        if train_csv is not None and train_csv.exists()
        else None
    )

    root = Path(cfg.run.output_dir) / cfg.run.run_name
    targets = (
        [(cfg.run.seed, root)]
        if seeds is None
        else [(s, root / f"seed_{s}") for s in seeds]
    )

    for seed, out_dir in targets:
        if seeds is not None and (out_dir / "summary.json").exists():
            print(f"Skipping seed {seed}: {out_dir / 'summary.json'} exists")
            continue

        seed_cfg = replace(cfg, run=replace(cfg.run, seed=seed))
        solver = build_solver(seed_cfg.run.solver, vae.latent_dim, seed_cfg.cma, seed)
        oracle = base_oracle.fresh_copy()

        summary, store = run_search(
            solver=solver,
            decode_fn=vae.decode,
            oracle=oracle,
            output_dir=out_dir,
            solver_name=seed_cfg.run.solver,
            seed=seed,
            oracle_budget=seed_cfg.run.oracle_budget,
            hit_threshold=seed_cfg.run.hit_threshold,
            resample_duplicates=seed_cfg.cma.resample_duplicates,
            screen_budget=seed_cfg.cma.screen_budget,
            screen_min_dist=seed_cfg.cma.screen_min_dist,
            train_fps=train_fps,
            save_all=seed_cfg.run.save_all,
        )
        (out_dir / "config.json").write_text(json.dumps(asdict(seed_cfg), indent=2))
        print_summary(summary, store, out_dir)


if __name__ == "__main__":
    main()
