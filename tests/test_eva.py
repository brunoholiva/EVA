"""Unit and integration tests for EVA."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import selfies as sf
from rdkit import Chem

from eva.chemistry import (
    canonicalize_smiles,
    circle_metrics,
    generic_scaffold,
    morgan_generator,
)
from eva.config import CMAConfig, Config, RunConfig
from eva.oracle import INVALID_OBJECTIVE, MinimolFeaturizer, Oracle, _resolve_device
from eva.search import run_search
from eva.solvers import CMAWalker, MultiCMA, NaiveSolver, build_solver
from eva.tracking import (
    ATTEMPT_COLUMNS,
    CANDIDATE_COLUMNS,
    CURVE_COLUMNS,
    WALKER_COLUMNS,
    CandidateStore,
)
from eva.vae import selfies_to_canonical


class _LengthFeaturizer:
    def transform(self, smiles: list[str]) -> np.ndarray:
        return np.array([[len(s)] for s in smiles], dtype=np.float32)


def test_config_loads_repo_toml() -> None:
    cfg = Config.from_toml("config.toml")
    assert cfg.cma.n_populations == 5
    assert cfg.cma.popsize == 18
    assert cfg.cma.sigma0 == 0.30
    assert cfg.cma.init_std == 0.0
    assert cfg.cma.batch_size == cfg.cma.n_populations * cfg.cma.popsize
    assert cfg.cma.stagnation_steps == 30
    assert cfg.cma.stagnation_tol == 0.01
    assert cfg.cma.resample_duplicates == 2
    assert cfg.cma.max_norm == 11.5
    assert cfg.cma.norm_penalty_alpha == 0.05
    assert cfg.cma.init_pool_path == "data/chembl_init_pool.npy"
    assert cfg.cma.screen_budget == 15_000
    assert cfg.cma.screen_min_dist == 5.0
    assert cfg.cma.opts == {"CMA_diagonal_decoding": 1, "minstd": 0.22}
    assert cfg.models.pca_path == "data/pca_chembl.joblib"
    assert cfg.run.solver == "pycma"
    assert cfg.run.oracle_budget == 100_000
    assert cfg.run.save_all is False


def test_config_opts_and_validation(tmp_path) -> None:
    p = tmp_path / "exp.toml"
    p.write_text(
        "[cma]\npopsize = 20\nstagnation_steps = 50\nresample_duplicates = 2\n"
        "[cma.opts]\nCMA_diagonal_decoding = 1\nminstd = 0.22\n"
        "[run]\noracle_budget = 500\n"
    )
    cfg = Config.from_toml(p)
    assert cfg.cma.stagnation_steps == 50
    assert cfg.cma.resample_duplicates == 2
    assert cfg.cma.opts == {"CMA_diagonal_decoding": 1, "minstd": 0.22}

    with pytest.raises(ValueError, match="stagnation_steps"):
        CMAConfig(stagnation_steps=-1)
    with pytest.raises(ValueError, match="stagnation_tol"):
        CMAConfig(stagnation_tol=-0.1)
    with pytest.raises(ValueError, match="resample_duplicates"):
        CMAConfig(resample_duplicates=-1)
    with pytest.raises(ValueError, match="max_norm"):
        CMAConfig(max_norm=-1.0)
    with pytest.raises(ValueError, match="norm_penalty_alpha"):
        CMAConfig(norm_penalty_alpha=-0.1)
    with pytest.raises(ValueError, match="init_pool_path"):
        CMAConfig(screen_budget=10, init_pool_path="")
    with pytest.raises(ValueError, match="CMA_mirrors"):
        CMAConfig(resample_duplicates=2, opts={"CMA_mirrors": True})
    # Explicitly allowed when resample_duplicates == 0 or CMA_mirrormethod == 0
    CMAConfig(resample_duplicates=0, opts={"CMA_mirrors": True})
    CMAConfig(resample_duplicates=2, opts={"CMA_mirrors": True, "CMA_mirrormethod": 0})
    with pytest.raises(ValueError, match="solver"):
        RunConfig(solver="grid")
    with pytest.raises(ValueError, match="oracle_budget"):
        RunConfig(oracle_budget=0)


def test_selfies_to_canonical_and_token_limit() -> None:
    assert selfies_to_canonical(sf.encoder("OCC")) == "CCO"
    assert selfies_to_canonical("") is None
    assert selfies_to_canonical("[C]" * 205) is None
    assert selfies_to_canonical("[CH3]") is None
    assert canonicalize_smiles("C(O)C") == "CCO"
    assert canonicalize_smiles("[CH2]C") is None
    assert canonicalize_smiles("not-a-smiles") is None


def test_generic_scaffold() -> None:
    assert generic_scaffold("c1ccccc1") == generic_scaffold("Cc1ccccc1")
    assert generic_scaffold("CCO") == "acyclic"
    assert generic_scaffold("invalid_smiles") == "invalid"
    hypervalent = (
        "COC1CNC(=O)SC(=O)/C(=C(/O)C=O)OC=CS12(=O)NC=C(OC=S)N=C(Oc1ccc(F)cc1-c1cccs1)O2"
    )
    assert generic_scaffold(hypervalent) not in ("invalid", "acyclic", "")


def test_circle_metrics_and_novelty_filtering() -> None:
    assert circle_metrics([], oracle_budget=100).novel_circles == 0
    assert circle_metrics([], oracle_budget=0).n_circles_max == 0

    # Close diaryl-urea analogs collapse to 1 circle
    analogs = [
        ("O=C(Nc1ccc(Cl)cc1)Nc1ccc(Cl)cc1", 0.70, 10),
        ("O=C(Nc1ccc(Cl)c(Cl)c1)Nc1ccc(Cl)cc1", 0.95, 20),
        ("Cc1ccc(NC(=O)Nc2ccc(Cl)cc2)cc1Cl", 0.85, 30),
    ]
    m_clones = circle_metrics(analogs, oracle_budget=100)
    assert m_clones.n_circles == 1
    assert m_clones.n_circles_max == 1
    assert m_clones.novel_circles == 1
    assert m_clones.novel_circles_08 == 1

    # Unrelated chemotypes form distinct circles; hits beyond budget are excluded
    diverse = [
        ("O=C(Nc1ccc(Cl)cc1)Nc1ccc(Cl)cc1", 0.90, 5),
        ("CCCCCCCCCCCCO", 0.80, 10),
        ("C1CCN(C2CCNCC2)CC1", 0.70, 15),
    ]
    m_all = circle_metrics(diverse, oracle_budget=100)
    assert m_all.n_circles == 3
    assert m_all.n_circles_max == 3
    assert m_all.novel_circles == 3
    assert m_all.novel_circles_08 == 2

    m_cut = circle_metrics(diverse, oracle_budget=12)
    assert m_cut.n_circles == 2
    assert m_cut.novel_circles == 2

    # Training-active novelty filter excludes close analogs (Tc > 0.65) from novel_circles
    gen = morgan_generator()
    train_fps = [
        gen.GetFingerprint(Chem.MolFromSmiles("O=C(Nc1ccc(Cl)cc1)Nc1ccc(Cl)cc1"))
    ]
    m_nov = circle_metrics(diverse, oracle_budget=100, train_fps=train_fps)
    assert m_nov.n_circles_max == 3  # unfiltered reference keeps all 3
    assert m_nov.novel_circles == 2  # diaryl-urea excluded as training clone
    assert m_nov.novel_circles_08 == 1  # only CCCCCCCCCCCCO is novel & P>=0.8
    assert m_nov.n_novel_hits == 2


def test_minimol_featurizer() -> None:
    feat = MinimolFeaturizer()
    assert feat.transform([]).shape == (0, 512)
    assert feat._model is None
    out = feat.transform(["CCO", "c1ccccc1"])
    assert out.shape == (2, 512)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()

    # Fallback path when a degenerate SMILES fails graph construction
    mixed = feat.transform(["CCO", "not-a-valid-smiles", "c1ccccc1"])
    assert mixed.shape == (3, 512)
    assert np.allclose(mixed[0], out[0], atol=1e-5)
    assert np.isnan(mixed[1]).all()
    assert np.allclose(mixed[2], out[1], atol=1e-5)

    oracle = Oracle(
        feat,
        lambda X: (
            np.full(len(X), 0.75)
            if np.isfinite(X).all()
            else (_ for _ in ()).throw(AssertionError("NaN reached predictor"))
        ),
    )
    batch = oracle.score(
        ["CCO", "not-a-valid-smiles", "not-a-valid-smiles", "c1ccccc1"]
    )
    assert batch.canonical == ["CCO", None, None, "c1ccccc1"]
    assert batch.n_valid == 2
    assert batch.n_oracle_calls == 2
    assert batch.n_duplicates == 0
    assert batch.objectives.tolist() == [
        0.75,
        INVALID_OBJECTIVE,
        INVALID_OBJECTIVE,
        0.75,
    ]


def test_oracle_deduplication_and_accounting() -> None:
    calls = [0]

    def predict(X: np.ndarray) -> np.ndarray:
        calls[0] += 1
        return np.clip(0.1 * X[:, 0], 0.0, 0.95)

    oracle = Oracle(_LengthFeaturizer(), predict)
    b1 = oracle.score(["CCO", "CCO", None, "c1ccccc1"])
    assert calls[0] == 1
    assert b1.n_valid == 3
    assert b1.n_duplicates == 1
    assert b1.n_oracle_calls == 2
    assert b1.oracle_mask.tolist() == [True, False, False, True]
    assert b1.objectives[0] > 0.0
    assert np.isclose(b1.objectives[1], b1.objectives[0])
    assert b1.objectives[2] == INVALID_OBJECTIVE
    assert b1.objectives[3] > b1.objectives[0]

    b2 = oracle.score(["CCO"])
    assert calls[0] == 1
    assert b2.n_oracle_calls == 0
    assert b2.n_duplicates == 1
    assert b2.oracle_mask.tolist() == [False]
    assert np.isclose(b2.objectives[0], b1.objectives[0])

    # fresh_copy shares model/featurizer with isolated seen/score caches
    fresh = oracle.fresh_copy()
    assert not fresh.seen
    b3 = fresh.score(["CCO"])
    assert b3.n_oracle_calls == 1
    assert calls[0] == 2


def test_resolve_device_cpu_fallback(monkeypatch) -> None:
    import torch

    assert _resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _resolve_device("cuda") == "cpu"
    assert _resolve_device("cuda:0") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _resolve_device("cuda:0") == "cuda:0"


def test_cma_walker_and_solvers() -> None:
    target = np.full(6, 1.5)
    cfg = CMAConfig(n_populations=1, popsize=14, sigma0=0.5, init_std=0.0)
    w = CMAWalker(0, 6, cfg, init_seed=1, es_seed=2)
    d0 = float(np.linalg.norm(w.mean - target))
    for _ in range(25):
        z = w.ask()
        w.tell(z, -np.sum((z - target) ** 2, axis=1))
    assert float(np.linalg.norm(w.mean - target)) < 0.25 * d0

    with pytest.raises(ValueError, match="cma.opts"):
        CMAWalker(0, 4, CMAConfig(opts={"popsize": 10}), 1, 2)

    mc = MultiCMA(dim=8, cfg=CMAConfig(n_populations=3, popsize=6), seed=42)
    z, wids = mc.ask()
    assert z.shape == (18, 8)
    assert wids.tolist() == [0] * 6 + [1] * 6 + [2] * 6
    mc.tell(z, np.linspace(-1.0, 0.9, 18))
    st = mc.stats()
    assert st.walker_spread > 0.0
    assert st.mean_norm_mean > 0.0
    assert st.sigma_mean > 0.0
    wstates = mc.walker_states()
    assert [ws.walker_id for ws in wstates] == [0, 1, 2]
    assert all(ws.steps == 1 and ws.steps_since_restart == 1 for ws in wstates)

    # Verify resample_batch updates requested indices and preserves others
    z2, _ = mc.ask()
    z2_orig = z2.copy()
    mc.resample_batch(z2, [2, 14])
    assert not np.allclose(z2[2], z2_orig[2])
    assert not np.allclose(z2[14], z2_orig[14])
    assert np.allclose(z2[0], z2_orig[0])
    assert np.allclose(z2[1], z2_orig[1])
    assert np.allclose(z2[3], z2_orig[3])

    # Verify restart counter and steps_since_restart reset when pycma stop() fires
    wr = CMAWalker(
        0, 4, CMAConfig(popsize=6, opts={"maxiter": 1}), init_seed=3, es_seed=4
    )
    wr.tell(wr.ask(), np.zeros(6))
    assert wr.state().restarts == 1
    assert wr.state().steps == 1
    assert wr.state().steps_since_restart == 0

    # Verify stagnation_steps restart with init_std=0.0 and init_std=1.0
    ws = CMAWalker(
        0,
        4,
        CMAConfig(popsize=6, init_std=0.0, stagnation_steps=3),
        init_seed=5,
        es_seed=6,
    )
    non_imp = np.linspace(0.05, 0.15, 6)
    ws.tell(ws.ask(), np.linspace(0.05, 0.20, 6))
    ws.tell(ws.ask(), non_imp)
    ws.tell(ws.ask(), non_imp)
    ws.tell(ws.ask(), np.linspace(0.05, 0.40, 6))  # reset
    ws.tell(ws.ask(), non_imp)
    ws.tell(ws.ask(), non_imp)
    ws.tell(ws.ask(), non_imp)  # restart
    assert ws.state().restarts == 1
    assert ws.state().steps_since_restart == 0
    assert ws.state().mean_norm == 0.0

    wp = CMAWalker(
        0,
        8,
        CMAConfig(popsize=6, init_std=1.0, stagnation_steps=2),
        init_seed=11,
        es_seed=12,
    )
    m0 = wp.mean.copy()
    assert np.linalg.norm(m0) > 0.0
    wp.tell(wp.ask(), np.linspace(0.1, 0.3, 6))
    wp.tell(wp.ask(), non_imp)
    wp.tell(wp.ask(), non_imp)
    assert wp.state().restarts == 1
    assert not np.allclose(wp.mean, m0)

    # Verify [cma.opts] bounds keep proposals and mean strictly inside box
    wb = CMAWalker(
        0,
        8,
        CMAConfig(popsize=8, sigma0=1.5, opts={"bounds": [-3.0, 3.0]}),
        init_seed=7,
        es_seed=8,
    )
    for _ in range(10):
        zb = wb.ask()
        assert np.all((zb >= -3.0) & (zb <= 3.0))
        wb.tell(zb, np.sum(zb, axis=1))
    assert np.all((wb.mean >= -3.0) & (wb.mean <= 3.0))

    nv = build_solver("naive", dim=8, cfg=CMAConfig(n_populations=2, popsize=5), seed=1)
    assert isinstance(nv, NaiveSolver)
    zn, wn = nv.ask()
    assert zn.shape == (10, 8)
    assert np.all(wn == -1)
    assert nv.walker_states() == []


def test_candidate_store_and_run_search(tmp_path) -> None:
    counter = [0]

    def decode_stub(z: np.ndarray) -> list[str | None]:
        out: list[str | None] = []
        for _ in range(len(z)):
            idx = counter[0]
            counter[0] += 1
            if idx % 6 == 0:
                out.append(None)
            elif idx % 4 == 0:
                out.append("c1ccccc1")
            elif idx % 2 == 0:
                out.append("C" * (idx + 1) + "c1ccccc1")
            else:
                out.append("C" * (idx + 1) + "c1ccc(-c2ccccc2)cc1")
        return out

    oracle = Oracle(
        _LengthFeaturizer(),
        lambda X: np.clip(0.2 + 0.03 * X[:, 0], 0.0, 0.92),
    )
    solver = build_solver(
        "pycma", dim=4, cfg=CMAConfig(n_populations=2, popsize=4), seed=7
    )

    out_off = tmp_path / "run_light"
    summary, store = run_search(
        solver=solver,
        decode_fn=decode_stub,
        oracle=oracle,
        output_dir=out_off,
        solver_name="pycma",
        seed=7,
        oracle_budget=14,
        hit_threshold=0.5,
        resample_duplicates=2,
        save_all=False,
        show_progress=False,
    )
    assert summary["stopped_on"] == "oracle_budget"
    assert summary["oracle_calls"] == 14
    assert not (out_off / "all_evaluations.csv").exists()
    assert isinstance(store, CandidateStore)

    curve = pd.read_csv(out_off / "curve.csv")
    assert list(curve.columns) == CURVE_COLUMNS
    cands = pd.read_csv(out_off / "candidates.csv")
    assert list(cands.columns) == CANDIDATE_COLUMNS
    walkers = pd.read_csv(out_off / "walkers.csv")
    assert list(walkers.columns) == WALKER_COLUMNS
    assert walkers["walker_id"].tolist() == [0, 1]
    assert int(walkers["attempts"].sum()) == summary["attempts"]
    assert int(walkers["oracle_calls"].sum()) == summary["oracle_calls"]
    assert int(walkers["duplicate_attempts"].sum()) == summary["duplicate_attempts"]
    assert int(walkers["invalid_attempts"].sum()) == summary["invalid_attempts"]
    assert int(walkers["n_hits_06"].sum()) == summary["n_hits_06"]
    assert summary["n_walkers"] == 2
    if summary["n_hits_06"] > 0:
        assert np.isclose(walkers["hit_share_06"].sum(), 1.0)
        assert np.isclose(walkers["hit_share_06"].max(), summary["top_walker_share_06"])
    saved = json.loads((out_off / "summary.json").read_text())
    assert saved["oracle_calls"] == summary["oracle_calls"]
    assert "novel_circles_06" in saved
    assert "novel_circles_08" in saved
    assert "n_novel_hits_06" in saved
    assert "n_circles_06" in saved
    assert "n_circles_max_06" in saved

    # Verify save_all=True writes all_evaluations.csv and naive writes empty walkers.csv
    out_all = tmp_path / "run_all"
    solver2 = build_solver(
        "naive", dim=4, cfg=CMAConfig(n_populations=2, popsize=4), seed=8
    )
    oracle2 = Oracle(
        _LengthFeaturizer(),
        lambda X: np.clip(0.2 + 0.03 * X[:, 0], 0.0, 0.92),
    )
    s2, _ = run_search(
        solver=solver2,
        decode_fn=decode_stub,
        oracle=oracle2,
        output_dir=out_all,
        solver_name="naive",
        seed=8,
        oracle_budget=10,
        save_all=True,
        show_progress=False,
    )
    evals = pd.read_csv(out_all / "all_evaluations.csv")
    assert list(evals.columns) == ATTEMPT_COLUMNS
    assert len(evals) == s2["attempts"]
    naive_walkers = pd.read_csv(out_all / "walkers.csv")
    assert list(naive_walkers.columns) == WALKER_COLUMNS
    assert len(naive_walkers) == 0
    assert s2["n_walkers"] == 0


def test_l2_sphere_max_norm_and_penalization() -> None:
    max_norm = 3.0
    cfg = CMAConfig(
        n_populations=2,
        popsize=6,
        sigma0=2.0,
        init_std=5.0,
        max_norm=max_norm,
        norm_penalty_alpha=0.1,
    )
    solver = build_solver("pycma", dim=16, cfg=cfg, seed=123)
    for w in solver.walkers:
        assert w.mean_norm <= max_norm + 1e-9

    z, _ = solver.ask()
    assert np.all(np.linalg.norm(z, axis=1) <= max_norm + 1e-9)
    assert any(
        w._last_raw_z is not None
        and np.any(np.linalg.norm(w._last_raw_z, axis=1) > max_norm)
        for w in solver.walkers
    )

    solver.resample_batch(z, [0, 3, 7])
    assert np.all(np.linalg.norm(z, axis=1) <= max_norm + 1e-9)

    target = np.full(16, 10.0)
    for _ in range(5):
        z, _ = solver.ask()
        assert np.all(np.linalg.norm(z, axis=1) <= max_norm + 1e-9)
        solver.tell(z, -np.linalg.norm(z - target, axis=1))
        for w in solver.walkers:
            assert w.mean_norm <= max_norm + 1e-9
            assert w._last_raw_z is None


def test_init_pool_sampling(tmp_path) -> None:
    pool = np.array([[1.0, -1.0, 0.5, 0.25], [-0.5, 0.75, -1.0, 1.5]], dtype=np.float32)
    pool_path = tmp_path / "pool.npy"
    np.save(pool_path, pool)

    cfg = CMAConfig(
        n_populations=3,
        popsize=4,
        sigma0=0.4,
        init_pool_path=str(pool_path),
        opts={"bounds": [-2.5, 2.5]},
    )
    solver = build_solver("pycma", dim=4, cfg=cfg, seed=99)
    for w in solver.walkers:
        assert any(np.allclose(w.mean, row, atol=1e-5) for row in pool)

    solver.walkers[0].restart()
    assert any(np.allclose(solver.walkers[0].mean, row, atol=1e-5) for row in pool)

    bad_cfg = CMAConfig(n_populations=1, popsize=4, init_pool_path=str(pool_path))
    with pytest.raises(ValueError, match="init_pool"):
        build_solver("pycma", dim=8, cfg=bad_cfg, seed=1)


def test_two_stage_screen_cma(tmp_path) -> None:
    rng = np.random.default_rng(0)
    pool = rng.uniform(-1.0, 1.0, size=(20, 4)).astype(np.float32)
    pool[0] = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    pool[1] = np.array([-2.0, -2.0, -2.0, -2.0], dtype=np.float32)
    pool_path = tmp_path / "screen_pool.npy"
    np.save(pool_path, pool)

    cfg = CMAConfig(
        n_populations=2,
        popsize=4,
        sigma0=0.3,
        stagnation_steps=5,
        init_pool_path=str(pool_path),
        screen_budget=10,
        screen_min_dist=1.0,
    )
    solver = build_solver("pycma", dim=4, cfg=cfg, seed=5)

    counter = [0]

    def decode_stub(z: np.ndarray) -> list[str | None]:
        out: list[str | None] = []
        for row in z:
            counter[0] += 1
            ring = "c1ccccc1" if float(np.sum(row)) >= 0 else "c1ccncc1"
            out.append("C" * (2 + counter[0]) + ring)
        return out

    oracle = Oracle(
        _LengthFeaturizer(),
        lambda X: np.clip(0.1 + 0.02 * X[:, 0], 0.0, 0.95),
    )
    summary, _ = run_search(
        solver=solver,
        decode_fn=decode_stub,
        oracle=oracle,
        output_dir=tmp_path / "run_screen",
        solver_name="pycma",
        seed=5,
        oracle_budget=26,
        screen_budget=10,
        screen_min_dist=1.0,
        show_progress=False,
    )
    assert summary["screen_calls"] == 10
    assert summary["screen_seeds_queued"] >= 2
    assert summary["oracle_calls"] == 26
    walkers = pd.read_csv(tmp_path / "run_screen" / "walkers.csv")
    assert (
        int(walkers["oracle_calls"].sum()) + summary["screen_calls"]
        == summary["oracle_calls"]
    )


def test_stagnation_tol_and_dd_cma_diagnostics() -> None:
    # Sub-tolerance noise ticks and cached duplicates must not reset stagnation
    cfg = CMAConfig(
        n_populations=1,
        popsize=6,
        sigma0=0.4,
        init_std=0.0,
        stagnation_steps=3,
        stagnation_tol=0.05,
    )
    w = CMAWalker(0, 4, cfg, init_seed=1, es_seed=2)
    w.tell(w.ask(), np.linspace(0.10, 0.40, 6), novel_mask=np.ones(6, dtype=bool))
    w.tell(w.ask(), np.linspace(0.10, 0.41, 6), novel_mask=np.ones(6, dtype=bool))
    w.tell(w.ask(), np.linspace(0.10, 0.95, 6), novel_mask=np.zeros(6, dtype=bool))
    assert w.restarts == 0
    w.tell(w.ask(), np.linspace(0.10, 0.43, 6), novel_mask=np.ones(6, dtype=bool))
    assert w.restarts == 1

    # Flat all-duplicate batch cleanly triggers pycma tolflatfitness restart
    w.tell(w.ask(), np.full(6, 0.85), novel_mask=np.zeros(6, dtype=bool))
    assert w.restarts == 2

    # sigma reflects minstd floor and axis_ratio uses linear stds
    w_diag = CMAWalker(
        0,
        8,
        CMAConfig(
            popsize=10,
            sigma0=0.30,
            opts={"CMA_diagonal_decoding": 1, "minstd": 0.22},
        ),
        init_seed=5,
        es_seed=6,
    )
    for _ in range(25):
        z = w_diag.ask()
        w_diag.tell(z, -np.sum((z * np.arange(1, 9)) ** 2, axis=1))
    assert w_diag.sigma >= 0.22 - 1e-6
    expected_ar = max(
        float(np.max(w_diag._es.stds) / np.min(w_diag._es.stds)),
        float(np.max(w_diag._es.sm.D) / np.min(w_diag._es.sm.D)),
    )
    assert np.isclose(w_diag.axis_ratio, expected_ar)
