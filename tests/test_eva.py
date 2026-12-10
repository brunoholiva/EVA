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
from eva.oracle import (
    INVALID_OBJECTIVE,
    MinimolFeaturizer,
    Oracle,
    _onnx_providers,
    _resolve_device,
)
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
    assert cfg.cma.init_pool_path == "data/chembl_init_pool_100k.npy"
    assert cfg.cma.screen_budget == 5_000
    assert cfg.cma.rescreen_budget == 2_500
    assert cfg.cma.screen_min_dist == 7.5
    assert cfg.cma.seed_min_score == 0.30
    assert cfg.cma.active_screen is True
    assert cfg.cma.ucb_beta == 0.50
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
    with pytest.raises(ValueError, match="seed_min_score"):
        CMAConfig(seed_min_score=-0.05)
    with pytest.raises(ValueError, match="seed_min_score"):
        CMAConfig(seed_min_score=1.05)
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
    assert _onnx_providers("cpu") == ["CPUExecutionProvider"]

    feat = MinimolFeaturizer()
    assert feat.transform([]).shape == (0, 512)
    assert feat._model is None
    out = feat.transform(["CCO", "c1ccccc1"])
    assert out.shape == (2, 512)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()

    feat_cpu = MinimolFeaturizer(device="cpu")
    out_cpu = feat_cpu.transform(["CCO", "c1ccccc1"])
    assert feat_cpu._model is not None
    assert feat_cpu._model.session.get_providers() == ["CPUExecutionProvider"]
    assert np.allclose(out, out_cpu, atol=1e-5)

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

    with pytest.raises(ValueError, match=r"cma\.opts"):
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
    assert summary["screen_waves"] == 1
    assert summary["screen_seeds_queued"] >= 2
    assert summary["oracle_calls"] == 26
    walkers = pd.read_csv(tmp_path / "run_screen" / "walkers.csv")
    assert (
        int(walkers["oracle_calls"].sum()) + summary["screen_calls"]
        == summary["oracle_calls"]
    )


def test_demand_driven_multiwave_rescreening(tmp_path) -> None:
    # 18 distinct 4D pool vectors; sum(z) > 2.0 encodes warm basins, <= 2.0 cold
    pool = np.zeros((18, 4), dtype=np.float32)
    for i in range(18):
        val = 1.0 if i % 6 == 0 else -0.5 - 0.05 * i
        pool[i] = np.array([val, val + 0.01 * i, -0.1 * i, 0.05 * i], dtype=np.float32)
    pool_path = tmp_path / "multiwave_pool.npy"
    np.save(pool_path, pool)

    cfg = CMAConfig(
        n_populations=2,
        popsize=3,
        sigma0=0.2,
        stagnation_steps=2,
        stagnation_tol=0.01,
        init_pool_path=str(pool_path),
        screen_budget=6,
        screen_min_dist=0.05,
        seed_min_score=0.60,
    )

    # Verify sample_screen_batch draws strictly without replacement across waves
    mc_check = MultiCMA(dim=4, cfg=cfg, seed=11)
    b1 = mc_check.screener.sample_screen_batch(6)
    b2 = mc_check.screener.sample_screen_batch(6)
    b3 = mc_check.screener.sample_screen_batch(6)
    assert mc_check.screener.has_unscreened_pool is False
    assert len(mc_check.screener.sample_screen_batch(6)) == 0
    stacked = np.vstack([b1, b2, b3])
    assert len(np.unique(np.round(stacked, 5), axis=0)) == 18

    # Verify non-restarting walker is preserved during a demand-driven refill
    mc_live = MultiCMA(dim=4, cfg=cfg, seed=12)
    mc_live.screener.set_seed_queue(
        [(pool[0], 0.85), (pool[6], 0.80), (pool[1], 0.10)], reinit_all=True
    )
    z_step, _ = mc_live.ask()
    # Walker 0 improves with non-flat scores; Walker 1 stays below seed_score -> pending restart
    mc_live.tell(z_step, np.array([0.70, 0.82, 0.92, 0.05, 0.10, 0.15]))
    z_step2, _ = mc_live.ask()
    mc_live.tell(z_step2, np.array([0.75, 0.88, 0.98, 0.05, 0.10, 0.15]))
    assert mc_live.walkers[0].steps_since_restart == 2
    assert mc_live.walkers[1].pending_restart is True
    assert mc_live.walkers[1].restarts == 0
    assert mc_live.walkers[1].steps_since_restart == 2
    assert mc_live.screener.needs_rescreen is True
    w0_mean_before = mc_live.walkers[0].mean.copy()
    mc_live.screener.set_seed_queue(
        [(pool[12], 0.88), (pool[1], 0.10)], reinit_all=False
    )
    assert mc_live.screener.needs_rescreen is False
    assert mc_live.walkers[0].steps_since_restart == 2
    assert mc_live.walkers[1].restarts == 1
    assert mc_live.walkers[1].steps_since_restart == 0
    assert np.allclose(mc_live.walkers[0].mean, w0_mean_before)
    assert np.allclose(mc_live.walkers[1].mean, pool[12])

    # End-to-end run_search: Wave 1 (6 calls) + CMA + Wave 2 (6 calls) + CMA + endgame (<12 left)
    solver = build_solver("pycma", dim=4, cfg=cfg, seed=21)
    uniq = [0]

    def decode_unique(z: np.ndarray) -> list[str | None]:
        out: list[str | None] = []
        for row in z:
            uniq[0] += 1
            ring = "c1ccccc1" if uniq[0] % 2 == 0 else "c1ccncc1"
            base = 35 if float(row[0]) > 0.5 else 2
            # Encode unique alkyl chain length offset gently or branched carbon
            k = uniq[0]
            tail = "C" * (k // 10 + 1) + ("(C)" * (k % 10))
            out.append("O" * base + tail + ring)
        return out

    oracle = Oracle(
        _LengthFeaturizer(),
        lambda X: np.clip(
            0.01 * X[:, 0] + np.where(X[:, 0] >= 35, 0.45, 0.05), 0.0, 0.99
        ),
    )
    summary, _ = run_search(
        solver=solver,
        decode_fn=decode_unique,
        oracle=oracle,
        output_dir=tmp_path / "run_multiwave",
        solver_name="pycma",
        seed=21,
        oracle_budget=42,
        screen_budget=6,
        screen_min_dist=0.05,
        seed_min_score=0.60,
        show_progress=False,
    )
    assert summary["screen_waves"] >= 2
    assert summary["screen_calls"] == 6 * summary["screen_waves"]
    assert summary["oracle_calls"] == 42
    walkers = pd.read_csv(tmp_path / "run_multiwave" / "walkers.csv")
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


def test_config_rejects_unknown_sections_and_keys(tmp_path) -> None:
    bad_cma = tmp_path / "bad_cma.toml"
    bad_cma.write_text("[cma]\nstagnation_step = 30\n")
    with pytest.raises(ValueError, match="Unknown key"):
        Config.from_toml(bad_cma)

    bad_top = tmp_path / "bad_top.toml"
    bad_top.write_text("[cam]\npopsize = 18\n")
    with pytest.raises(ValueError, match="Unknown top-level TOML section"):
        Config.from_toml(bad_top)


def test_oracle_nonfinite_prediction_and_cached_p_active() -> None:
    fail_once = [True]

    def flaky_predict(X: np.ndarray) -> np.ndarray:
        out = np.clip(0.2 * X[:, 0], 0.0, 0.9)
        if fail_once[0] and len(out) >= 2:
            fail_once[0] = False
            out[1] = np.nan
        return out

    oracle = Oracle(_LengthFeaturizer(), flaky_predict)
    b1 = oracle.score(["CCO", "c1ccccc1", "CCO", None])
    assert b1.canonical == ["CCO", None, "CCO", None]
    assert b1.oracle_mask.tolist() == [True, False, False, False]
    assert b1.n_oracle_calls == 1
    assert b1.n_valid == 2
    assert b1.n_duplicates == 1
    assert "c1ccccc1" not in oracle.seen
    assert "c1ccccc1" not in oracle.scores
    assert np.isclose(b1.p_active[0], 0.6)
    assert np.isnan(b1.p_active[1])
    assert np.isclose(b1.p_active[2], 0.6)
    assert np.isnan(b1.p_active[3])

    # Re-evaluating c1ccccc1 succeeds cleanly once predictor returns finite score
    b2 = oracle.score(["c1ccccc1"])
    assert b2.n_oracle_calls == 1
    assert np.isclose(b2.p_active[0], 0.9)


def test_score_capped_topup_and_search_tell_on_featurizer_failure(tmp_path) -> None:
    class _SelectiveFailFeaturizer:
        def transform(self, smiles: list[str]) -> np.ndarray:
            rows = []
            for s in smiles:
                if s.startswith("Br"):
                    rows.append([np.nan])
                else:
                    rows.append([float(len(s))])
            return np.array(rows, dtype=np.float32)

    oracle = Oracle(
        _SelectiveFailFeaturizer(),
        lambda X: np.clip(0.05 * X[:, 0], 0.0, 0.95),
    )
    # 2 budget left; 1st novel fails featurization -> 3rd novel automatically tops up to 2 calls
    capped = oracle.score_capped(["Brc1ccccc1", "CCO", "c1ccccc1", "Cc1ccccc1"], 2)
    assert capped.n_oracle_calls == 2
    assert capped.included_mask.tolist() == [True, True, True, False]
    assert capped.has_excluded is True

    # In run_search: when a capped batch has featurizer failures leaving budget > 0 after
    # exhausting all batch proposals, solver.tell() must still be called (no double ask)
    step_idx = [0]

    def decode_with_cap_failures(z: np.ndarray) -> list[str | None]:
        step_idx[0] += 1
        out: list[str | None] = []
        for i in range(len(z)):
            if step_idx[0] == 2 and i < len(z) - 1:
                out.append("Br" + "C" * (i + 1) + "c1ccccc1")
            else:
                out.append("C" * (step_idx[0] * 10 + i + 1) + "c1ccccc1")
        return out

    cfg = CMAConfig(n_populations=1, popsize=4, sigma0=0.3, max_norm=5.0)
    solver = build_solver("pycma", dim=4, cfg=cfg, seed=3)
    summary, _ = run_search(
        solver=solver,
        decode_fn=decode_with_cap_failures,
        oracle=Oracle(
            _SelectiveFailFeaturizer(),
            lambda X: np.clip(0.02 * X[:, 0], 0.0, 0.95),
        ),
        output_dir=tmp_path / "cap_fail_run",
        solver_name="pycma",
        seed=3,
        oracle_budget=6,  # step 1 charges 4; step 2 has remaining=2, 3 fail + 1 succeeds -> step 3 finishes
        show_progress=False,
    )
    assert summary["oracle_calls"] == 6
    assert summary["stopped_on"] == "oracle_budget"
    assert solver.walkers[0].steps >= 2


def test_cma_walker_none_and_vector_bounds() -> None:
    w_hi = CMAWalker(
        0,
        4,
        CMAConfig(popsize=6, init_std=5.0, opts={"bounds": [None, 1.0]}),
        init_seed=1,
        es_seed=2,
    )
    assert np.all(w_hi.mean <= 1.0)

    lo_vec = [-1.0, -2.0, -3.0, -4.0]
    hi_vec = [1.0, 2.0, 3.0, 4.0]
    w_vec = CMAWalker(
        0,
        4,
        CMAConfig(popsize=6, init_std=10.0, opts={"bounds": [lo_vec, hi_vec]}),
        init_seed=3,
        es_seed=4,
    )
    assert np.all(w_vec.mean >= np.array(lo_vec))
    assert np.all(w_vec.mean <= np.array(hi_vec))


def test_vae_encode_invalid_and_oov_return_nan(monkeypatch) -> None:
    import torch
    from sklearn.decomposition import PCA

    import eva.vae as vae_mod

    pca = PCA(n_components=3, whiten=True, random_state=0)
    pca.fit(np.random.default_rng(0).normal(loc=2.0, scale=1.0, size=(30, 6)))

    vae_obj = object.__new__(vae_mod.ChemBedVAE)
    vae_obj.device = torch.device("cpu")
    vae_obj._vae = object()
    vae_obj.raw_latent_dim = 6
    vae_obj._pca = pca
    vae_obj.latent_dim = 3

    def fake_encode(smiles_list: list[str], _vae, batch_size: int = 256):
        if any("Si" in s for s in smiles_list):
            raise KeyError("OOV token [Si]")
        arr = np.tile(np.arange(6, dtype=np.float32), (len(smiles_list), 1))
        return torch.from_numpy(arr).unsqueeze(1)

    monkeypatch.setattr(vae_mod.enc, "encode_multiple_smiles", fake_encode)

    res = vae_obj.encode(["CCO", "not_a_smiles", "C[Si](C)(C)C", "c1ccccc1"])
    assert res.shape == (4, 3)
    assert np.isfinite(res[0]).all()
    assert np.isnan(res[1]).all()
    assert np.isnan(res[2]).all()
    assert np.allclose(res[0], res[3])


def test_active_surrogate_screening(tmp_path) -> None:
    with pytest.raises(ValueError, match="rescreen_budget"):
        CMAConfig(rescreen_budget=-1)
    with pytest.raises(ValueError, match="ucb_beta"):
        CMAConfig(ucb_beta=-0.1)
    with pytest.raises(ValueError, match="init_pool_path"):
        CMAConfig(active_screen=True, init_pool_path="")

    # Synthetic 8D pool with two warm Gaussian islands and 90% cold background:
    # Wave 1 (medoids) + Wave 2 (RBF-UCB) must strongly enrich warm points over random
    rng = np.random.default_rng(0)
    c1 = np.full(8, 4.0)
    c2 = np.full(8, -4.0)
    cold = rng.normal(0.0, 2.5, size=(270, 8))
    warm1 = c1 + rng.normal(0.0, 0.35, size=(15, 8))
    warm2 = c2 + rng.normal(0.0, 0.35, size=(15, 8))
    pool = np.vstack([cold, warm1, warm2]).astype(np.float32)
    pool_path = tmp_path / "active_pool.npy"
    np.save(pool_path, pool)

    def true_score(z_arr: np.ndarray) -> np.ndarray:
        d1 = np.linalg.norm(z_arr - c1, axis=1)
        d2 = np.linalg.norm(z_arr - c2, axis=1)
        return np.where(np.minimum(d1, d2) < 1.8, 0.80, 0.02)

    cfg = CMAConfig(
        n_populations=2,
        popsize=4,
        sigma0=0.25,
        stagnation_steps=2,
        init_pool_path=str(pool_path),
        screen_budget=60,
        rescreen_budget=25,
        screen_min_dist=0.5,
        seed_min_score=0.50,
        active_screen=True,
        ucb_beta=0.5,
    )
    mc = MultiCMA(dim=8, cfg=cfg, seed=7, latent_scales=np.linspace(1.0, 2.0, 8))
    w1 = mc.screener.sample_screen_batch(60)
    assert w1.shape == (60, 8)
    mc.screener.record_screen_observations(w1, true_score(w1))
    mc.screener.set_seed_queue([(w1[0], 0.85), (w1[1], 0.80)], reinit_all=True)
    z_step, _ = mc.ask()
    mc.tell(
        z_step, np.full(len(z_step), 0.95), novel_mask=np.ones(len(z_step), dtype=bool)
    )
    # Stage 2 walker steps do not append to Stage 1 surrogate history
    assert len(mc.screener.obs_z) == 60
    w2 = mc.screener.sample_screen_batch(25)
    assert w2.shape == (25, 8)
    # Wave 2 picks must also respect min_dist=0.5 against already-popped seeds
    for popped in mc.screener.popped_seeds:
        assert float(np.min(np.linalg.norm(w2 - popped, axis=1))) >= 0.5 - 1e-9
    # Wave 2 active UCB must pull far more warm points than 10% random base rate (~2.5)
    assert int((true_score(w2) >= 0.50).sum()) >= 8

    # End-to-end run_search integration verifying Wave 1 = 12 calls + Wave 2 = 6 calls (rescreen_budget)
    from dataclasses import replace

    uniq = [0]

    def decode_fn(z_arr: np.ndarray) -> list[str | None]:
        out: list[str | None] = []
        sc = true_score(z_arr)
        for val in sc:
            uniq[0] += 1
            k = uniq[0]
            tail = "C" * (k // 10 + 1) + ("(C)" * (k % 10))
            prefix = "O" * 35 if val >= 0.50 else "O" * 2
            out.append(prefix + tail + "c1ccccc1")
        return out

    oracle = Oracle(
        _LengthFeaturizer(),
        lambda X: np.where(X[:, 0] >= 35, 0.80, 0.05),
    )
    e2e_cfg = replace(cfg, screen_budget=12, rescreen_budget=6)
    solver = build_solver("pycma", dim=8, cfg=e2e_cfg, seed=9)
    summary, _ = run_search(
        solver=solver,
        decode_fn=decode_fn,
        oracle=oracle,
        output_dir=tmp_path / "run_active",
        solver_name="pycma",
        seed=9,
        oracle_budget=48,
        cma_cfg=e2e_cfg,
        show_progress=False,
    )
    assert summary["oracle_calls"] == 48
    assert summary["screen_waves"] >= 2
    assert summary["screen_calls"] == 12 + 6 * (summary["screen_waves"] - 1)


def test_store_dedup_tracker_exception_close_and_csv_validation(tmp_path) -> None:
    from eva.chemistry import read_activity_csv
    from eva.oracle import predict_p_active
    from eva.tracking import RunTracker

    store = CandidateStore(hit_threshold=0.75)
    store.add("CCO", 0.55, walker_id=0, step=0, oracle_call=1)
    store.add("CCO", 0.55, walker_id=0, step=1, oracle_call=2)
    assert store.n_hits_05 == 1
    assert len(store) == 0

    err_dir = tmp_path / "err_tracker"
    with (
        pytest.raises(ValueError, match="abort"),
        RunTracker(
            err_dir,
            solver_name="pycma",
            seed=1,
            oracle_budget=10,
            save_all=True,
            show_progress=False,
        ) as tr,
    ):
        tr.record_attempt("CCO", charged=True, p_active=0.7, walker_id=0, step=0)
        raise ValueError("abort")
    assert tr._f_curve.closed
    assert tr._f_all is not None and tr._f_all.closed
    assert not (err_dir / "summary.json").exists()

    class _DummyModel:
        n_features_in_ = 2
        show_progress_bar = True

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            assert self.show_progress_bar is False
            return np.column_stack([1.0 - X[:, 0], X[:, 0]])

    model = _DummyModel()
    preds = predict_p_active(np.array([[0.2, 1.0], [0.8, 2.0]]), model)  # type: ignore[arg-type]
    assert np.allclose(preds, [0.2, 0.8])
    assert model.show_progress_bar is False

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError, match="No SMILES column"):
        read_activity_csv(bad_csv)


def test_unwhitened_spacing_and_summit_taboo() -> None:
    from eva.search import _select_spaced_seeds

    # 1. _select_spaced_seeds measures distance in z * latent_scales while returning whitened z
    scales = np.array([10.0, 0.1, 1.0, 1.0])
    z_a = np.array([0.0, 0.0, 0.0, 0.0])
    z_b = np.array(
        [0.0, 8.0, 0.0, 0.0]
    )  # whitened d=8.0, but unwhitened d=0.8 (noise axis!)
    z_c = np.array(
        [0.8, 0.0, 0.0, 0.0]
    )  # whitened d=0.8, but unwhitened d=8.0 (major PC!)
    picked = _select_spaced_seeds(
        [z_a, z_b, z_c], [0.9, 0.8, 0.7], min_dist=5.0, latent_scales=scales
    )
    assert len(picked) == 2
    assert np.allclose(picked[0][0], z_a)
    assert np.allclose(picked[1][0], z_c)

    # 2. Converged walker summit taboo prunes nearby queued flank seeds on restart
    cfg = CMAConfig(
        n_populations=2,
        popsize=6,
        sigma0=0.2,
        stagnation_steps=1,
        stagnation_tol=0.05,
        screen_min_dist=5.0,
        seed_min_score=0.30,
    )
    solver = MultiCMA(
        dim=4, cfg=cfg, seed=7, latent_scales=np.array([2.0, 2.0, 2.0, 2.0])
    )
    # Seed 0 at origin, Seed 1 far away, Seed 2 at [3.0,0,0,0] (clears origin: d_unw=6.0>=5.0,
    # but collides once Walker 0 climbs to ~[0.67,0,0,0]: d_unw=4.67<5.0), Seed 3 cold (<0.30)
    solver.screener.set_seed_queue(
        [
            (np.array([0.0, 0.0, 0.0, 0.0]), 0.90),
            (np.array([0.0, 10.0, 0.0, 0.0]), 0.85),
            (np.array([3.0, 0.0, 0.0, 0.0]), 0.80),
            (np.array([-10.0, -10.0, 0.0, 0.0]), 0.10),
        ],
        reinit_all=True,
    )
    assert len(solver.screener.popped_seeds) == 2

    # Drive Walker 0's population to [10.0, 0.0, 0.0, 0.0] on 1 stagnant step (0.50 < 0.90)
    z1, _ = solver.ask()
    z1[:6] = np.array([10.0, 0.0, 0.0, 0.0]) + 0.01 * z1[:6]
    solver.walkers[0]._last_raw_z = None
    objs = np.array(
        [0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.95, 0.93, 0.91, 0.4, 0.3, 0.2]
    )
    solver.tell(z1, objs, novel_mask=np.ones(len(z1), dtype=bool))

    # Converged summit [10,0,0,0] is recorded separately from popped_seeds, prunes flank
    # seed [3.0,0,0,0] if colliding, and exposes cold seed (0.10 < 0.30) -> needs_rescreen
    assert len(solver.screener.converged_summits_buffer) >= 1
    assert len(solver.screener.popped_seeds) == 2
    assert solver.screener.needs_rescreen is True


def test_tier1_vae_decode_and_parallel_minimol_bit_exactness() -> None:
    import types

    import torch
    from chembed import decode as chembed_dec

    from eva.oracle import _collate_minimol_graphs, _featurize_minimol_one
    from eva.vae import ChemBedVAE

    # 1. Parallel vs serial MinimolFeaturizer on CPU must be bit-for-bit identical
    diverse_batch = [
        "CCO",
        "c1ccccc1",
        "C",  # single heavy atom (0 edges)
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "COc1ccc(S(=O)(=O)Nc2ncccn2)cc1",
        "O=C(Nc1ccc(Cl)cc1)Nc1ccc(F)cc1",
        "CC1CCN(C(=O)c2ccc(Br)cc2)CC1",
        "Fc1ccc(-c2nc(N3CCOCC3)nc3ccccc23)cc1",
        "C[C@H](N)C(=O)O",
    ] * 2  # 20 >= _MINIMOL_PARALLEL_MIN_BATCH (16)

    feat_serial = MinimolFeaturizer(batch_size=7, device="cpu", n_workers=1)
    feat_parallel = MinimolFeaturizer(batch_size=7, device="cpu", n_workers=2)
    try:
        x_serial = feat_serial.transform(diverse_batch)
        x_parallel = feat_parallel.transform(diverse_batch)
        assert np.array_equal(x_serial, x_parallel)

        # Verify raw collated ONNX feed arrays match stock MinimolONNX.collate byte-for-byte
        assert feat_serial._model is not None
        stock_feeds = feat_serial._model.collate(
            [feat_serial._model.featurize_one(s) for s in diverse_batch[:7]]
        )
        fast_items = [
            _featurize_minimol_one(s, feat_serial._model.featurization_kwargs)
            for s in diverse_batch[:7]
        ]
        assert all(it is not None for it in fast_items)
        fast_feeds = _collate_minimol_graphs(
            [it for it in fast_items if it is not None]
        )
        assert set(fast_feeds.keys()) == set(stock_feeds.keys())
        for key in stock_feeds:
            assert fast_feeds[key].dtype == stock_feeds[key].dtype
            assert np.array_equal(fast_feeds[key], stock_feeds[key])

        # Mixed valid + invalid batch >= 16 must isolate NaNs to invalid rows identically
        mixed_batch = list(diverse_batch)
        mixed_batch[3] = "not-a-valid-smiles"
        mixed_batch[14] = "also_invalid(("
        x_mix_serial = feat_serial.transform(mixed_batch)
        x_mix_parallel = feat_parallel.transform(mixed_batch)
        assert np.isnan(x_mix_parallel[3]).all()
        assert np.isnan(x_mix_parallel[14]).all()
        valid_rows = [i for i in range(len(mixed_batch)) if i not in (3, 14)]
        assert np.array_equal(x_mix_serial[valid_rows], x_mix_parallel[valid_rows])
    finally:
        feat_parallel.close()

    # 2. ChemBedVAE.decode bulk CPU token transfer + LRU cache matches stock chembed decode
    vocab = ["<START>", "<STOP>", "[C]", "[O]", "[=C]", "[Branch1]"]

    def fake_decode_inference(batch: torch.Tensor) -> torch.Tensor:
        bsz = batch.shape[0]
        logits = torch.full((bsz, 5, len(vocab)), -10.0)
        for row_i in range(bsz):
            # Alternate between ethanol ([C][C][O]<STOP>) and methanol ([C][O]<STOP>)
            toks = (
                [2, 2, 3, 1, 1] if float(batch[row_i, 0, 0]) >= 0.0 else [2, 3, 1, 1, 1]
            )
            for pos, tok in enumerate(toks):
                logits[row_i, pos, tok] = 10.0
        return logits

    stub_vae = ChemBedVAE.__new__(ChemBedVAE)
    stub_vae.device = torch.device("cpu")
    stub_vae._pca = None
    stub_vae._vae = types.SimpleNamespace(
        device=torch.device("cpu"),
        vocab=vocab,
        eval=lambda: None,
        decode_inference=fake_decode_inference,
    )
    z_in = np.array([[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0], [-0.5, 0.0], [0.0, 0.0]])
    selfies_to_canonical.cache_clear()
    fast_decoded = stub_vae.decode(z_in, batch_size=2)
    ref_selfies = chembed_dec.decode_zs_to_selfies(
        torch.as_tensor(z_in, dtype=torch.float32).unsqueeze(1),
        stub_vae._vae,
        batch_size=2,
    )
    ref_decoded = [selfies_to_canonical(s) for s in ref_selfies]
    assert fast_decoded == ref_decoded == ["CCO", "CO", "CCO", "CO", "CCO"]
    assert selfies_to_canonical.cache_info().hits >= 3
