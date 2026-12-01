"""Multi-seed REINVENT 4 benchmark runner backed by EVA's exact TabPFN + MiniMol oracle.

Loads EVA's TabPFN + MiniMol oracle once in this process, serves it over a
local ephemeral HTTP port for each seed, and invokes REINVENT 4 from its
isolated ``external/REINVENT4/.venv`` environment.

Usage::

    # Apples-to-apples (no diversity filter, 3 seeds, 100k oracle budget)
    uv run python benchmarks/reinvent/run_reinvent.py --mode no_df --seeds 1,2,3

    # Practical reference (standard IdenticalMurckoScaffold DF)
    uv run python benchmarks/reinvent/run_reinvent.py --mode with_df --seeds 1,2,3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eva.chemistry import load_training_active_fps  # noqa: E402
from eva.oracle import Oracle  # noqa: E402
from eva.server import OracleSession, start_oracle_server  # noqa: E402
from eva.tracking import print_summary  # noqa: E402

REINVENT_ROOT = REINVENT_DEFAULT = REPO_ROOT / "external" / "REINVENT4"
REINVENT_BIN = REINVENT_ROOT / ".venv" / "bin" / "reinvent"
DEFAULT_PRIOR = REINVENT_ROOT / "priors" / "reinvent.prior"
PLUGIN_ROOT = REPO_ROOT / "benchmarks" / "reinvent"


def render_reinvent_toml(
    *,
    mode: str,
    prior_file: Path,
    server_url: str,
    out_dir: Path,
    device: str,
    batch_size: int,
    sigma: int,
    learning_rate: float,
    max_steps: int,
    df_type: str,
    df_bucket_size: int,
    df_minscore: float,
    df_penalty_function: str,
) -> str:
    """Render a self-contained REINVENT 4 ``staged_learning`` TOML config."""
    prior_str = str(prior_file.resolve())
    summary_prefix = str((out_dir / "reinvent_stage").resolve())
    chkpt_file = str((out_dir / "agent.chkpt").resolve())
    json_cfg = str((out_dir / "reinvent_resolved.json").resolve())

    df_block = ""
    if mode == "with_df":
        df_block = f"""
[diversity_filter]
type = "{df_type}"
bucket_size = {df_bucket_size}
minscore = {df_minscore}
penalty_function = "{df_penalty_function}"
"""
    elif mode != "no_df":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'no_df' or 'with_df'")

    return f"""run_type = "staged_learning"
device = "{device}"
json_out_config = "{json_cfg}"

[parameters]
summary_csv_prefix = "{summary_prefix}"
use_checkpoint = false
purge_memories = false
prior_file = "{prior_str}"
agent_file = "{prior_str}"
batch_size = {batch_size}
randomize_smiles = true
isomeric_smiles = false
tb_isim = false

[learning_strategy]
type = "dap"
sigma = {sigma}
rate = {learning_rate}
{df_block}
[[stage]]
chkpt_file = "{chkpt_file}"
termination = "null"
min_steps = 0
max_steps = {max_steps}

[stage.scoring]
type = "arithmetic_mean"
parallel = 1

[[stage.scoring.component]]
[stage.scoring.component.EvaOracle]

[[stage.scoring.component.EvaOracle.endpoint]]
name = "TabPFN_P_active"
weight = 1.0
params.server_url = "{server_url}"
params.timeout = 300.0
"""


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("no_df", "with_df"), required=True)
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--oracle-budget", type=int, default=100_000)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--prior-file", type=Path, default=DEFAULT_PRIOR)
    p.add_argument(
        "--predictor-path",
        type=Path,
        default=Path("data/predictor/tabpfn_minimol.joblib"),
    )
    p.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/predictor/predictor_training_data.csv"),
    )
    p.add_argument("--oracle-device", type=str, default="cuda:0")
    p.add_argument("--reinvent-device", type=str, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--sigma", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=0.0001)
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--df-type", type=str, default="IdenticalMurckoScaffold")
    p.add_argument("--df-bucket-size", type=int, default=25)
    p.add_argument("--df-minscore", type=float, default=0.4)
    p.add_argument("--df-penalty-function", type=str, default="Step")
    p.add_argument("--hit-threshold", type=float, default=0.5)
    p.add_argument("--save-all", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run REINVENT 4 across all requested seeds against EVA's pinned oracle."""
    args = _parse_args(argv)
    if not REINVENT_BIN.exists():
        raise SystemExit(
            f"REINVENT4 binary not found at {REINVENT_BIN}. "
            "Run `uv sync --directory external/REINVENT4` first."
        )
    if not args.prior_file.exists():
        raise SystemExit(f"Prior file not found at {args.prior_file}")

    run_name = args.run_name or f"reinvent_{args.mode}"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    root = args.output_dir / run_name

    pending = [s for s in seeds if not (root / f"seed_{s}" / "summary.json").exists()]
    if not pending:
        print(f"All requested seeds {seeds} already complete under {root}")
        return

    print(
        f"Loading MiniMol + TabPFN oracle ({args.predictor_path}) on "
        f"{args.oracle_device}"
    )
    base_oracle = Oracle.from_pretrained(args.predictor_path, device=args.oracle_device)
    train_fps = (
        load_training_active_fps(args.train_csv) if args.train_csv.exists() else None
    )

    for seed in seeds:
        out_dir = root / f"seed_{seed}"
        if (out_dir / "summary.json").exists():
            print(f"Skipping seed {seed}: {out_dir / 'summary.json'} exists")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)

        oracle = base_oracle.fresh_copy()
        session = OracleSession(
            oracle,
            out_dir,
            solver_name=run_name,
            seed=seed,
            oracle_budget=args.oracle_budget,
            hit_threshold=args.hit_threshold,
            train_fps=train_fps,
            save_all=args.save_all,
            extra_config={
                "mode": args.mode,
                "prior_file": str(args.prior_file),
                "predictor_path": str(args.predictor_path),
                "oracle_device": args.oracle_device,
                "reinvent_device": args.reinvent_device,
                "batch_size": args.batch_size,
                "sigma": args.sigma,
                "learning_rate": args.learning_rate,
                "df_type": args.df_type if args.mode == "with_df" else None,
                "df_bucket_size": (
                    args.df_bucket_size if args.mode == "with_df" else None
                ),
                "df_minscore": args.df_minscore if args.mode == "with_df" else None,
                "df_penalty_function": (
                    args.df_penalty_function if args.mode == "with_df" else None
                ),
            },
        )
        server, _, base_url = start_oracle_server(session, host="127.0.0.1", port=0)
        score_url = f"{base_url}/score"

        toml_path = out_dir / "reinvent_config.toml"
        toml_path.write_text(
            render_reinvent_toml(
                mode=args.mode,
                prior_file=args.prior_file,
                server_url=score_url,
                out_dir=out_dir,
                device=args.reinvent_device,
                batch_size=args.batch_size,
                sigma=args.sigma,
                learning_rate=args.learning_rate,
                max_steps=args.max_steps,
                df_type=args.df_type,
                df_bucket_size=args.df_bucket_size,
                df_minscore=args.df_minscore,
                df_penalty_function=args.df_penalty_function,
            )
        )

        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{PLUGIN_ROOT}{os.pathsep}{prev_pp}" if prev_pp else str(PLUGIN_ROOT)
        )
        log_path = out_dir / "reinvent.log"
        cmd = [
            str(REINVENT_BIN),
            "-s",
            str(seed),
            "-l",
            str(log_path),
            str(toml_path),
        ]

        try:
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"REINVENT4 exited with code {proc.returncode} (see {log_path})"
                )
            summary = session.finalize()
        except BaseException:
            session.close()
            raise
        finally:
            server.shutdown()
            server.server_close()

        print_summary(summary, session.store, out_dir)


if __name__ == "__main__":
    main()
