"""Tests for EVA's local HTTP oracle server, ChEMBL screen, and REINVENT4 renderer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import FilterCatalog

from eva.chemistry import morgan_generator
from eva.oracle import Oracle
from eva.server import OracleSession, start_oracle_server

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "reinvent"))

from evaluate import evaluate_seed_dir  # noqa: E402
from run_chembl_screen import run_chembl_screen_seed  # noqa: E402
from run_reinvent import render_reinvent_toml  # noqa: E402


class _StubFeaturizer:
    def transform(self, smiles: list[str]) -> np.ndarray:
        return np.array([[len(s)] for s in smiles], dtype=np.float32)


def _post_json(url: str, payload: dict) -> dict:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_oracle_server_budget_dedup_and_audit(tmp_path: Path) -> None:
    oracle = Oracle(
        _StubFeaturizer(),
        lambda X: np.clip(0.3 + 0.05 * X[:, 0], 0.0, 0.95),
    )
    out_dir = tmp_path / "seed_1"
    session = OracleSession(
        oracle,
        out_dir,
        solver_name="reinvent_no_df",
        seed=1,
        oracle_budget=4,
        hit_threshold=0.5,
        save_all=True,
        show_progress=False,
    )
    server, _, base_url = start_oracle_server(session, host="127.0.0.1", port=0)
    try:
        with urlopen(f"{base_url}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["oracle_calls"] == 0

        # Batch 1: 2 unique valid + 1 duplicate (non-canonical) + 1 invalid
        r1 = _post_json(
            f"{base_url}/score",
            {"smiles": ["OCC", "CCO", "not-a-smiles", "c1ccccc1"]},
        )
        assert r1["oracle_calls"] == 2
        assert r1["budget_exhausted"] is False
        assert np.isclose(r1["scores"][0], r1["scores"][1])
        assert r1["scores"][2] == 0.0
        assert r1["scores"][3] > r1["scores"][0]

        # Batch 2: 3 novel molecules when only 2 remain -> strict cap at 4
        r2 = _post_json(
            f"{base_url}/score",
            {"smiles": ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]},
        )
        assert r2["oracle_calls"] == 4
        assert r2["budget_exhausted"] is True
        assert r2["scores"][0] > 0.0
        assert r2["scores"][1] > 0.0
        assert r2["scores"][2] == 0.0

        # Batch 3 after exhaustion: 0 extra calls charged
        r3 = _post_json(
            f"{base_url}/score",
            {"smiles": ["OCC", "CCCCc1ccccc1"]},
        )
        assert r3["oracle_calls"] == 4
        assert r3["budget_exhausted"] is True
        assert np.isclose(r3["scores"][0], r1["scores"][0])
        assert r3["scores"][1] == 0.0
    finally:
        server.shutdown()
        server.server_close()

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["oracle_calls"] == 4
    assert summary["duplicate_attempts"] == 1
    assert summary["invalid_attempts"] == 1
    assert summary["stopped_on"] == "oracle_budget"
    assert (out_dir / "candidates.csv").exists()
    assert (out_dir / "curve.csv").exists()
    assert (out_dir / "walkers.csv").exists()
    assert (out_dir / "all_evaluations.csv").exists()

    cands = pd.read_csv(out_dir / "candidates.csv")
    assert len(cands) >= 2
    assert (cands["oracle_call"] <= 4).all()

    gen = morgan_generator()
    train_fps = [gen.GetFingerprint(Chem.MolFromSmiles("CCCCCCCC"))]
    pains_p = FilterCatalog.FilterCatalogParams()
    pains_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_p = FilterCatalog.FilterCatalogParams()
    brenk_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    evaluated = evaluate_seed_dir(
        out_dir,
        train_fps,
        gen,
        FilterCatalog.FilterCatalog(pains_p),
        FilterCatalog.FilterCatalog(brenk_p),
    )
    assert evaluated["hits_06"] >= 1
    assert evaluated["dup_rate_pct"] > 0.0


def test_render_reinvent_toml(tmp_path: Path) -> None:
    prior = tmp_path / "reinvent.prior"
    prior.write_bytes(b"stub")

    no_df = render_reinvent_toml(
        mode="no_df",
        prior_file=prior,
        server_url="http://127.0.0.1:9999/score",
        out_dir=tmp_path,
        device="cuda:0",
        batch_size=64,
        sigma=128,
        learning_rate=1e-4,
        max_steps=20000,
        df_type="IdenticalMurckoScaffold",
        df_bucket_size=25,
        df_minscore=0.4,
        df_penalty_function="Step",
    )
    assert "[diversity_filter]" not in no_df
    assert "[stage.scoring.component.EvaOracle]" in no_df

    with_df = render_reinvent_toml(
        mode="with_df",
        prior_file=prior,
        server_url="http://127.0.0.1:9999/score",
        out_dir=tmp_path,
        device="cuda:0",
        batch_size=64,
        sigma=128,
        learning_rate=1e-4,
        max_steps=20000,
        df_type="IdenticalMurckoScaffold",
        df_bucket_size=25,
        df_minscore=0.4,
        df_penalty_function="Step",
    )
    assert "[diversity_filter]" in with_df
    assert 'type = "IdenticalMurckoScaffold"' in with_df


def test_oracle_session_close_and_chembl_screen(tmp_path: Path) -> None:
    # Interrupted session.close() must NOT write summary.json
    oracle_int = Oracle(_StubFeaturizer(), lambda X: np.full(len(X), 0.7))
    int_dir = tmp_path / "interrupted"
    sess_int = OracleSession(
        oracle_int,
        int_dir,
        solver_name="reinvent_no_df",
        seed=3,
        oracle_budget=10,
        show_progress=False,
    )
    sess_int.score_smiles(["CCO", "c1ccccc1"])
    sess_int.close()
    assert not (int_dir / "summary.json").exists()

    # Random ChEMBL screen excludes forbidden SMILES and caps at oracle_budget
    pool = ["CCO", "OCC", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]
    out_dir = tmp_path / "chembl_seed_1"
    summary, _ = run_chembl_screen_seed(
        chembl_lines=pool,
        forbidden={"CCO"},
        featurizer=_StubFeaturizer(),
        predict_fn=lambda X: np.clip(0.3 + 0.05 * X[:, 0], 0.0, 0.95),
        out_dir=out_dir,
        run_name="chembl_random_screen",
        seed=1,
        oracle_budget=3,
        batch_size=2,
        show_progress=False,
    )
    assert summary["oracle_calls"] == 3
    assert summary["stopped_on"] == "oracle_budget"
    cands = pd.read_csv(out_dir / "candidates.csv")
    assert "CCO" not in set(cands["canonical_smiles"])
