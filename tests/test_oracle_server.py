"""Tests for EVA's local HTTP oracle server, ChEMBL screen, and REINVENT4 renderer."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import FilterCatalog

from benchmarks.reinvent.run_reinvent import render_reinvent_toml
from eva.chemistry import morgan_generator
from eva.oracle import Oracle
from eva.server import OracleSession, start_oracle_server
from scripts.evaluate import evaluate_seed_dir
from scripts.run_chembl_screen import run_chembl_screen_seed
from scripts.view_circles import compute_circles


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


def test_oracle_server_capped_featurizer_failure_and_post_finalize(
    tmp_path: Path,
) -> None:
    class _FailBromoFeaturizer:
        def transform(self, smiles: list[str]) -> np.ndarray:
            return np.array(
                [[np.nan] if "Br" in s else [float(len(s))] for s in smiles],
                dtype=np.float32,
            )

    oracle = Oracle(
        _FailBromoFeaturizer(),
        lambda X: np.clip(0.3 + 0.05 * X[:, 0], 0.0, 0.95),
    )
    out_dir = tmp_path / "srv_cap_fail"
    session = OracleSession(
        oracle,
        out_dir,
        solver_name="reinvent_with_df",
        seed=2,
        oracle_budget=3,
        show_progress=False,
    )
    # 3 budget left; 2 of 4 novel SMILES fail featurization -> session must stay open at 2/3 calls!
    r1 = session.score_smiles(["Brc1ccccc1", "BrCC", "CCO", "c1ccccc1"])
    assert r1["oracle_calls"] == 2
    assert r1["budget_exhausted"] is False
    assert not (out_dir / "summary.json").exists()

    # Subsequent call must NOT raise ValueError on closed curve.csv and must reach budget=3
    r2 = session.score_smiles(["Cc1ccccc1", "CCc1ccccc1"])
    assert r2["oracle_calls"] == 3
    assert r2["budget_exhausted"] is True
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["stopped_on"] == "oracle_budget"
    assert summary["oracle_calls"] == 3

    # Manual finalize() before budget exhaustion must also guard subsequent score_smiles() calls
    out_early = tmp_path / "srv_early_fin"
    sess_early = OracleSession(
        Oracle(_StubFeaturizer(), lambda X: np.full(len(X), 0.8)),
        out_early,
        solver_name="reinvent_no_df",
        seed=4,
        oracle_budget=10,
        show_progress=False,
    )
    sess_early.score_smiles(["CCO"])
    fin = sess_early.finalize()
    assert fin["stopped_on"] == "client_finished"
    after = sess_early.score_smiles(["CCO", "c1ccccc1"])
    assert after["oracle_calls"] == 1
    assert after["budget_exhausted"] is False
    assert np.isclose(after["scores"][0], 0.8)
    assert after["scores"][1] == 0.0


def test_evaluate_min_p_and_view_circles_novelty(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_1"
    seed_dir.mkdir()
    (seed_dir / "config.json").write_text(json.dumps({"hit_threshold": 0.5}))
    (seed_dir / "summary.json").write_text(
        json.dumps(
            {
                "n_circles_max_06": 2,
                "n_circles_06": 2,
                "restarts": 0,
                "attempts": 2,
                "duplicate_attempts": 0,
            }
        )
    )
    pd.DataFrame(
        [
            {
                "rank": 1,
                "canonical_smiles": "O=C(Nc1ccc(Cl)cc1)Nc1ccc(Cl)cc1",
                "p_active": 0.92,
                "generic_scaffold": "O=C(Nc1ccccc1)Nc1ccccc1",
                "walker_id": 0,
                "step": 1,
                "oracle_call": 1,
            },
            {
                "rank": 2,
                "canonical_smiles": "CCCCCCCCCCCCO",
                "p_active": 0.68,
                "generic_scaffold": "acyclic",
                "walker_id": -1,
                "step": -1,
                "oracle_call": 2,
            },
        ]
    ).to_csv(seed_dir / "candidates.csv", index=False)

    gen = morgan_generator()
    train_fps = [
        gen.GetFingerprint(Chem.MolFromSmiles("O=C(Nc1ccc(Cl)cc1)Nc1ccc(Cl)cc1"))
    ]
    pains_p = FilterCatalog.FilterCatalogParams()
    pains_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_p = FilterCatalog.FilterCatalogParams()
    brenk_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    pains_cat = FilterCatalog.FilterCatalog(pains_p)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_p)

    # At min_p=0.80, only the 0.92 hit qualifies -> all_circles must be 1 (not stale 2 from summary!)
    ev_08 = evaluate_seed_dir(
        seed_dir, train_fps, gen, pains_cat, brenk_cat, min_p=0.80
    )
    assert ev_08["all_circles"] == 1
    assert ev_08["all_circles_greedy"] == 1
    assert ev_08["nov_circles"] == 0

    with pytest.warns(RuntimeWarning, match="hit_threshold"):
        evaluate_seed_dir(seed_dir, train_fps, gen, pains_cat, brenk_cat, min_p=0.40)

    # view_circles.compute_circles filters training clones when train_fps is supplied
    assert (
        len(compute_circles("seed_1", results_dir=str(tmp_path), min_p_active=0.60))
        == 2
    )
    nov_c = compute_circles(
        "seed_1",
        results_dir=str(tmp_path),
        min_p_active=0.60,
        train_fps=train_fps,
        packing="greedy",
    )
    assert len(nov_c) == 1
    assert nov_c[0]["center_row"]["canonical_smiles"] == "CCCCCCCCCCCCO"


def test_oracle_server_malformed_requests_and_context_manager(tmp_path: Path) -> None:
    out_ctx = tmp_path / "ctx_interrupted"
    with (
        pytest.raises(RuntimeError, match="boom"),
        OracleSession(
            Oracle(_StubFeaturizer(), lambda X: np.full(len(X), 0.7)),
            out_ctx,
            solver_name="reinvent_no_df",
            seed=1,
            oracle_budget=5,
            show_progress=False,
        ) as sess,
    ):
        sess.score_smiles(["CCO"])
        raise RuntimeError("boom")
    assert sess._tracker._f_curve.closed
    assert not (out_ctx / "summary.json").exists()

    sess_http = OracleSession(
        Oracle(_StubFeaturizer(), lambda X: np.full(len(X), 0.7)),
        tmp_path / "http_bad",
        solver_name="reinvent_no_df",
        seed=1,
        oracle_budget=5,
        show_progress=False,
    )
    server, _, base_url = start_oracle_server(sess_http, host="127.0.0.1", port=0)
    try:
        bad_req = Request(
            f"{base_url}/score",
            data=b"not-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        sess_http.close()
