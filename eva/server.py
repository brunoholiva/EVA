"""Local HTTP server exposing EVA's MiniMol + TabPFN oracle to external baselines.

Used by REINVENT 4 (isolated environment) and ChEMBL random screening so every
method shares the exact same pinned RDKit/MiniMol/TabPFN stack, SMILES
canonicalization, deduplication, strict ``oracle_budget`` cap, and output files.

Standalone usage::

    uv run python -m eva.server --output-dir results/ext/seed_1 --port 8765
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import traceback
import warnings
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any

from eva.chemistry import canonicalize_smiles, load_training_active_fps
from eva.oracle import Oracle, configure_cuda_allocator
from eva.tracking import CandidateStore, RunTracker


class OracleSession:
    """Budget-capped scoring session backed by EVA's ``Oracle`` and ``RunTracker``.

    Parameters
    ----------
    oracle : Oracle
        Deduplicating EVA oracle instance.
    output_dir : Path
        Directory where ``candidates.csv``, ``curve.csv``, ``walkers.csv``,
        ``summary.json``, and ``config.json`` are written.
    solver_name : str
        Baseline identifier stored in ``curve.csv`` and ``summary.json``.
    seed : int
        Random seed label stored in outputs.
    oracle_budget : int
        Strict maximum number of unique valid molecules charged to the oracle.
    hit_threshold : float, default=0.5
        Minimum ``P(active)`` saved into ``candidates.csv``.
    save_all : bool, default=False
        Whether to stream every scored attempt to ``all_evaluations.csv``.
    show_progress : bool, default=True
        Whether to display a ``tqdm`` progress bar over ``oracle_budget``.
    extra_config : dict, optional
        Metadata written to ``config.json`` alongside session settings.
    """

    def __init__(
        self,
        oracle: Oracle,
        output_dir: Path,
        *,
        solver_name: str,
        seed: int,
        oracle_budget: int,
        hit_threshold: float = 0.5,
        train_fps: Sequence[Any] | None = None,
        save_all: bool = False,
        show_progress: bool = True,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        if oracle_budget <= 0:
            raise ValueError(f"oracle_budget must be >= 1, got {oracle_budget}")
        self.oracle = oracle
        self.output_dir = Path(output_dir)
        self.solver_name = solver_name
        self.seed = int(seed)
        self.oracle_budget = int(oracle_budget)
        self.hit_threshold = float(hit_threshold)
        self.save_all = bool(save_all)
        self.extra_config = dict(extra_config) if extra_config else {}

        self._tracker = RunTracker(
            self.output_dir,
            solver_name=self.solver_name,
            seed=self.seed,
            oracle_budget=self.oracle_budget,
            hit_threshold=self.hit_threshold,
            train_fps=train_fps,
            save_all=self.save_all,
            show_progress=show_progress,
        )
        self.step = 0
        self._lock = threading.Lock()
        self._finalized = False
        self._summary: dict[str, Any] | None = None

    def __enter__(self) -> OracleSession:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close open tracker resources on exit."""
        self.close()

    @property
    def store(self) -> CandidateStore:
        """Candidate store collecting hits for this session."""
        return self._tracker.store

    @property
    def oracle_calls(self) -> int:
        """Unique valid molecules scored so far."""
        return self._tracker.oracle_calls

    @property
    def budget_exhausted(self) -> bool:
        """Return ``True`` once ``oracle_calls`` reaches ``oracle_budget``."""
        return self._tracker.oracle_calls >= self.oracle_budget

    def _cached_score(self, smi: Any) -> float:
        """Look up cached score for *smi* after session finalization."""
        if not isinstance(smi, str):
            return 0.0
        if smi in self.oracle.scores:
            return float(self.oracle.scores[smi])
        can = canonicalize_smiles(smi)
        if can is not None and can in self.oracle.scores:
            return float(self.oracle.scores[can])
        return 0.0

    def score_smiles(self, raw_smiles: list[str]) -> dict[str, Any]:
        """Canonicalize, deduplicate, and score *raw_smiles* within ``oracle_budget``."""
        with self._lock:
            if self._finalized or self.budget_exhausted:
                return {
                    "scores": [self._cached_score(smi) for smi in raw_smiles],
                    "oracle_calls": self._tracker.oracle_calls,
                    "oracle_budget": self.oracle_budget,
                    "budget_exhausted": self.budget_exhausted,
                }

            canonical = [
                canonicalize_smiles(s) if isinstance(s, str) else None
                for s in raw_smiles
            ]
            remaining = self.oracle_budget - self._tracker.oracle_calls
            capped = self.oracle.score_capped(canonical, remaining)

            prev_calls = self._tracker.oracle_calls
            out_scores = [0.0] * len(raw_smiles)
            for idx, included in enumerate(capped.included_mask):
                if not included:
                    continue
                smi = capped.canonical[idx]
                charged = bool(capped.oracle_mask[idx])
                pa = float(capped.p_active[idx])
                self._tracker.record_attempt(
                    smi,
                    charged=charged,
                    p_active=pa if charged else float("nan"),
                    walker_id=-1,
                    step=self.step,
                )
                if smi is not None and pa >= 0.0:
                    out_scores[idx] = pa

            self._tracker.log_curve(self.step)
            self._tracker.update_progress(
                prev_calls,
                best=f"{self._tracker.store.best_p_active:.3f}",
                h60=self._tracker.store.n_hits_06,
                scaff60=self._tracker.store.unique_scaffolds_06,
                dup=(
                    f"{100.0 * self._tracker.dup_attempts / max(1, self._tracker.attempts):.1f}%"
                ),
            )
            self.step += 1

            exhausted = self.budget_exhausted
            if exhausted:
                self._finalize_locked()

            return {
                "scores": out_scores,
                "oracle_calls": self._tracker.oracle_calls,
                "oracle_budget": self.oracle_budget,
                "budget_exhausted": exhausted,
            }

    def _finalize_locked(self) -> dict[str, Any]:
        """Write EVA-compatible output files once (caller must hold ``self._lock``)."""
        if self._finalized and self._summary is not None:
            return self._summary

        stopped_on = (
            "oracle_budget"
            if self._tracker.oracle_calls >= self.oracle_budget
            else "client_finished"
        )
        summary = self._tracker.finalize(steps=self.step, stopped_on=stopped_on)
        cfg_payload = {
            "solver": self.solver_name,
            "seed": self.seed,
            "oracle_budget": self.oracle_budget,
            "hit_threshold": self.hit_threshold,
            "save_all": self.save_all,
            **self.extra_config,
        }
        (self.output_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2))
        self._finalized = True
        self._summary = summary
        return summary

    def finalize(self) -> dict[str, Any]:
        """Thread-safe flush of all EVA output artifacts."""
        with self._lock:
            return self._finalize_locked()

    def close(self) -> None:
        """Close open file handles and progress bar without writing ``summary.json``."""
        with self._lock:
            self._tracker.close()


def _make_handler(session: OracleSession) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to *session*."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "oracle_calls": session.oracle_calls,
                        "oracle_budget": session.oracle_budget,
                        "budget_exhausted": session.budget_exhausted,
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length header"}
                )
                return
            if length < 0:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "negative Content-Length"}
                )
                return

            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"}
                )
                return

            if not isinstance(body, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"}
                )
                return

            try:
                if self.path == "/score":
                    smiles = body.get("smiles")
                    if not isinstance(smiles, list):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "JSON body must contain list field 'smiles'"},
                        )
                        return
                    self._send_json(HTTPStatus.OK, session.score_smiles(smiles))
                elif self.path == "/finalize":
                    summary = session.finalize()
                    self._send_json(
                        HTTPStatus.OK, {"status": "finalized", "summary": summary}
                    )
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

    return _Handler


def start_oracle_server(
    session: OracleSession,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[HTTPServer, threading.Thread, str]:
    """Start a single-threaded background ``HTTPServer`` serving *session*.

    Single-threaded serving keeps all TabPFN CUDA calls on one fixed thread.
    Returns ``(server, thread, base_url)``.
    """
    server = HTTPServer((host, port), _make_handler(session))
    bound_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{bound_port}"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--solver-name", type=str, default="external")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--oracle-budget", type=int, default=100_000)
    p.add_argument("--hit-threshold", type=float, default=0.5)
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
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--port-file", type=Path, default=None)
    p.add_argument("--save-all", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run a standalone EVA oracle HTTP server until interrupted."""
    args = _parse_args(argv)
    configure_cuda_allocator(args.device)
    print(f"Loading MiniMol + TabPFN oracle ({args.predictor_path}) on {args.device}")
    oracle = Oracle.from_pretrained(args.predictor_path, device=args.device)
    if args.train_csv.exists():
        train_fps = load_training_active_fps(args.train_csv)
    else:
        warnings.warn(
            f"Training data CSV not found at {args.train_csv}; "
            "novel_circles metrics will be unfiltered.",
            RuntimeWarning,
            stacklevel=2,
        )
        train_fps = None
    session = OracleSession(
        oracle,
        args.output_dir,
        solver_name=args.solver_name,
        seed=args.seed,
        oracle_budget=args.oracle_budget,
        hit_threshold=args.hit_threshold,
        train_fps=train_fps,
        save_all=args.save_all,
        show_progress=not args.quiet,
        extra_config={
            "predictor_path": str(args.predictor_path),
            "device": args.device,
        },
    )
    server, _, base_url = start_oracle_server(session, host=args.host, port=args.port)
    if args.port_file is not None:
        args.port_file.parent.mkdir(parents=True, exist_ok=True)
        args.port_file.write_text(str(server.server_address[1]))
    print(f"EVA Oracle server listening at {base_url}/score")

    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        server.shutdown()
        server.server_close()
        session.finalize()


if __name__ == "__main__":
    main()
