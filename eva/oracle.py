"""MiniMol 512D featurization, TabPFN v3.5 scoring, and deduplicating Oracle."""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Callable
from contextlib import contextmanager, redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
from rdkit import Chem
from rdkit.rdBase import DisableLog

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier

DisableLog("rdApp.*")

INVALID_OBJECTIVE: float = -1.0
"""Maximization objective assigned to invalid molecular decodes."""

N_MINIMOL_FEATURES: int = 512
"""Dimensionality of MiniMol ONNX molecular fingerprints."""


def _ensure_pandas_tools_stub() -> None:
    """Stub ``rdkit.Chem.PandasTools`` for rdkit 2023.9.6 + pandas 2.3 compatibility."""
    if "rdkit.Chem.PandasTools" in sys.modules:
        return
    stub = types.ModuleType("rdkit.Chem.PandasTools")
    sys.modules["rdkit.Chem.PandasTools"] = stub
    Chem.PandasTools = stub


class MinimolFeaturizer:
    """Compute 512D MiniMol fingerprints lazily via ``minimol-onnx``."""

    n_features = N_MINIMOL_FEATURES

    def __init__(self, batch_size: int = 512) -> None:
        self._model = None
        self.batch_size = batch_size

    def transform(self, smiles: list[str]) -> np.ndarray:
        """Featurize *smiles* into ``(n, 512)`` float32 features.

        Any rare molecule that fails graph construction receives ``NaN`` rows so
        a single degenerate decode cannot abort a search run.
        """
        if not smiles:
            return np.empty((0, self.n_features), dtype=np.float32)
        if self._model is None:
            _ensure_pandas_tools_stub()
            from minimol_onnx import MinimolONNX

            self._model = MinimolONNX(batch_size=self.batch_size)
        try:
            return self._model(smiles)
        except Exception:
            return self._transform_fallback(smiles)

    def _transform_fallback(self, smiles: list[str]) -> np.ndarray:
        """Featurize molecule-by-molecule when a batch contains a broken graph."""
        assert self._model is not None
        out = np.full((len(smiles), self.n_features), np.nan, dtype=np.float32)
        good_idx: list[int] = []
        datas = []
        for i, s in enumerate(smiles):
            try:
                datas.append(self._model.featurize_one(s))
                good_idx.append(i)
            except Exception:
                continue
        for start in range(0, len(datas), self.batch_size):
            sub_idx = good_idx[start : start + self.batch_size]
            feeds = self._model.collate(datas[start : start + self.batch_size])
            out[sub_idx] = self._model.session.run(None, feeds)[0]
        return out


def move_model_to_device(model: TabPFNClassifier, device: str) -> TabPFNClassifier:
    """Transfer TabPFN parameters and cached KV tensors to *device*."""
    model.to(device)
    if hasattr(model, "executor_") and hasattr(model.executor_, "kv_caches"):
        model.executor_.kv_caches = [
            cache.to(device) for cache in model.executor_.kv_caches
        ]
    return model


def _resolve_device(device: str) -> str:
    """Fall back to ``'cpu'`` when a CUDA device is requested but unavailable."""
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    return device


def load_tabpfn(path: str | Path, device: str = "cuda") -> TabPFNClassifier:
    """Load a joblib-persisted ``TabPFNClassifier`` onto *device* (falls back to CPU)."""
    target_device = _resolve_device(device)
    model: TabPFNClassifier = joblib.load(path)
    model.inference_precision = "autocast"
    if target_device != "cpu":
        conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments" not in conf:
            extra = "expandable_segments:True"
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{conf},{extra}" if conf else extra
        move_model_to_device(model, target_device)
    return model


@contextmanager
def _quiet_stderr():
    """Silence TabPFN's internal tqdm progress bar on stderr."""
    with open(os.devnull, "w") as devnull, redirect_stderr(devnull):
        yield


def predict_p_active(X: np.ndarray, model: TabPFNClassifier) -> np.ndarray:
    """Return ``P(active)`` in ``[0, 1]`` for feature matrix *X*."""
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and X.shape[1] != expected:
        raise ValueError(
            f"Feature dimension mismatch: got {X.shape[1]}, model expects {expected}"
        )
    with _quiet_stderr():
        probs = model.predict_proba(X)
    return np.asarray(probs[:, 1], dtype=np.float64)


def cap_novel_batch(
    canonical: list[str | None],
    seen: set[str],
    remaining_budget: int,
) -> tuple[list[str | None], list[bool], bool]:
    """Truncate novel SMILES in *canonical* so at most *remaining_budget* are charged.

    Returns ``(batch_for_oracle, included_mask, hit_cap)`` where invalid and
    duplicate entries are retained while novel entries beyond *remaining_budget*
    are excluded.
    """
    novel_planned: set[str] = set()
    batch_for_oracle: list[str | None] = []
    included_mask: list[bool] = []
    hit_cap = False

    for can in canonical:
        if can is None or can in seen or can in novel_planned:
            batch_for_oracle.append(can)
            included_mask.append(True)
        elif len(novel_planned) < remaining_budget:
            novel_planned.add(can)
            batch_for_oracle.append(can)
            included_mask.append(True)
        else:
            hit_cap = True
            included_mask.append(False)
    return batch_for_oracle, included_mask, hit_cap


@dataclass
class BatchScore:
    """Evaluation output for one batch of decoded canonical SMILES."""

    canonical: list[str | None]
    objectives: np.ndarray
    p_active: np.ndarray
    oracle_mask: np.ndarray
    n_valid: int
    n_duplicates: int
    n_oracle_calls: int


class Oracle:
    """Deduplicating molecular scorer backed by MiniMol + TabPFN.

    First-seen valid canonical SMILES are featurized and scored once. Invalid
    (``None``) decodes receive ``INVALID_OBJECTIVE`` (``-1.0``) and consume
    zero oracle calls. Duplicate valid canonical SMILES also consume zero
    oracle calls and return their cached true ``P(active)`` in ``objectives``
    so Active CMA-ES does not assign negative covariance weights to revisited
    peaks.

    Parameters
    ----------
    featurizer : MinimolFeaturizer or compatible
        Transforms ``list[str]`` into a 2D feature array.
    predict_fn : callable
        Maps feature matrix ``X`` to 1D ``P(active)`` probabilities.
    """

    def __init__(
        self,
        featurizer,
        predict_fn: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self._featurizer = featurizer
        self._predict_fn = predict_fn
        self.seen: set[str] = set()
        self.scores: dict[str, float] = {}

    @classmethod
    def from_pretrained(
        cls,
        predictor_path: str | Path,
        device: str = "cuda",
    ) -> Oracle:
        """Load ``MinimolFeaturizer`` and ``TabPFN`` from *predictor_path*."""
        model = load_tabpfn(predictor_path, device=device)
        featurizer = MinimolFeaturizer()
        return cls(featurizer, lambda X: predict_p_active(X, model))

    def fresh_copy(self) -> Oracle:
        """Create a new ``Oracle`` sharing the loaded model with cleared seen/score caches."""
        return Oracle(self._featurizer, self._predict_fn)

    def score(self, canonical: list[str | None]) -> BatchScore:
        """Score a batch of canonical SMILES (``None`` for invalid decodes)."""
        out_canonical = list(canonical)
        n = len(out_canonical)
        valid_mask = np.zeros(n, dtype=bool)
        oracle_mask = np.zeros(n, dtype=bool)

        for i, smi in enumerate(out_canonical):
            if smi is not None:
                valid_mask[i] = True
                if smi not in self.seen:
                    self.seen.add(smi)
                    oracle_mask[i] = True

        objectives = np.full(n, INVALID_OBJECTIVE, dtype=np.float64)
        p_active = np.zeros(n, dtype=np.float64)

        idx = np.flatnonzero(oracle_mask)
        if len(idx) > 0:
            novel_smiles = [out_canonical[i] for i in idx]  # type: ignore[misc]
            X = self._featurizer.transform(novel_smiles)
            feat_ok = np.isfinite(X).all(axis=1)
            if not feat_ok.all():
                bad_smiles = {out_canonical[i] for i in idx[~feat_ok]}
                for s in bad_smiles:
                    if s is not None:
                        self.seen.discard(s)
                for j, smi in enumerate(out_canonical):
                    if smi in bad_smiles:
                        out_canonical[j] = None
                        valid_mask[j] = False
                        oracle_mask[j] = False
                idx = idx[feat_ok]
                X = X[feat_ok]

            if len(idx) > 0:
                pa = np.asarray(self._predict_fn(X), dtype=np.float64)
                finite = np.isfinite(pa)
                good = idx[finite]
                objectives[good] = pa[finite]
                p_active[good] = pa[finite]
                for g, val in zip(good, pa[finite]):
                    smi_g = out_canonical[int(g)]
                    if smi_g is not None:
                        self.scores[smi_g] = float(val)

        # Return cached true P(active) for duplicate valid SMILES (0 oracle calls)
        for j in np.flatnonzero(valid_mask & ~oracle_mask):
            smi_d = out_canonical[int(j)]
            if smi_d is not None and smi_d in self.scores:
                objectives[int(j)] = self.scores[smi_d]

        n_valid = int(valid_mask.sum())
        n_oracle = int(oracle_mask.sum())
        return BatchScore(
            canonical=out_canonical,
            objectives=objectives,
            p_active=p_active,
            oracle_mask=oracle_mask,
            n_valid=n_valid,
            n_duplicates=n_valid - n_oracle,
            n_oracle_calls=n_oracle,
        )
