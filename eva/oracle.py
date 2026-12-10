"""MiniMol 512D featurization, TabPFN v3.5 scoring, and deduplicating Oracle."""

from __future__ import annotations

import atexit
import multiprocessing
import os
import sys
import types
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from rdkit import Chem

import eva.chemistry as _chem  # noqa: F401  (ensures RDKit logs are disabled once)

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier

INVALID_OBJECTIVE: float = -1.0
"""Maximization objective assigned to invalid molecular decodes."""

N_MINIMOL_FEATURES: int = 512
"""Dimensionality of MiniMol ONNX molecular fingerprints."""

_MINIMOL_FEATURE_KEYS: tuple[str, ...] = (
    "feat",
    "edge_feat",
    "edge_index",
    "laplacian_eigvec",
    "laplacian_eigval",
    "rw_return_probs",
)
_MINIMOL_PARALLEL_MIN_BATCH: int = 16
_MINIMOL_DEFAULT_MAX_WORKERS: int = 6
_GraphItem = tuple[int, dict[str, np.ndarray]]
_MINIMOL_WORKER_KWARGS: dict[str, Any] | None = None


def _shutdown_executor_ref(
    pool_ref: weakref.ReferenceType[ProcessPoolExecutor],
) -> None:
    """Terminate a live ``ProcessPoolExecutor`` cleanly at interpreter shutdown."""
    pool = pool_ref()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def _init_minimol_worker(featurization_kwargs: dict[str, Any]) -> None:
    """Initialize one spawned CPU worker for parallel MiniMol graph construction."""
    global _MINIMOL_WORKER_KWARGS
    import torch
    from rdkit.rdBase import DisableLog

    DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _ensure_pandas_tools_stub()
    _MINIMOL_WORKER_KWARGS = featurization_kwargs


def _featurize_minimol_one(
    smiles: str, featurization_kwargs: dict[str, Any]
) -> _GraphItem | None:
    """Build NumPy graph arrays matching ``MinimolONNX.featurize_one`` (or ``None``)."""
    import torch
    from minimol_onnx.minimol_feat.featurizer import mol_to_pyggraph

    try:
        data = mol_to_pyggraph(
            smiles, on_error="raise", mask_nan="raise", **featurization_kwargs
        )
        if isinstance(data, str):
            return None
        arrays: dict[str, np.ndarray] = {}
        for key in _MINIMOL_FEATURE_KEYS:
            val = data[key]
            if isinstance(val, torch.Tensor):
                if val.dtype == torch.half:
                    val = val.float()
                elif val.dtype == torch.int32:
                    val = val.long()
                arrays[key] = val.numpy()
            else:
                arrays[key] = np.asarray(val)
        return int(data.num_nodes), arrays
    except Exception as exc:
        if _is_fatal_runtime_error(exc):
            raise
        return None


def _featurize_minimol_chunk(smiles_chunk: list[str]) -> list[_GraphItem | None]:
    """Featurize a chunk of SMILES inside a spawned CPU worker process."""
    assert _MINIMOL_WORKER_KWARGS is not None
    kwargs = _MINIMOL_WORKER_KWARGS
    return [_featurize_minimol_one(s, kwargs) for s in smiles_chunk]


def _collate_minimol_graphs(items: Sequence[_GraphItem]) -> dict[str, np.ndarray]:
    """Collate pre-featurized NumPy graphs matching ``MinimolONNX.collate``."""
    feeds: dict[str, list[np.ndarray]] = {key: [] for key in _MINIMOL_FEATURE_KEYS}
    batch_index: list[np.ndarray] = []
    node_offset = 0

    for graph_index, (num_nodes, arrays) in enumerate(items):
        for key in _MINIMOL_FEATURE_KEYS:
            if key != "edge_index":
                feeds[key].append(arrays[key])
        edge_index = arrays["edge_index"]
        if edge_index.size:
            feeds["edge_index"].append(edge_index.astype(np.int64) + node_offset)
        batch_index.append(np.full(num_nodes, graph_index, dtype=np.int64))
        node_offset += num_nodes

    out: dict[str, np.ndarray] = {
        key: np.concatenate(feeds[key]).astype(np.float32)
        for key in _MINIMOL_FEATURE_KEYS
        if key != "edge_index"
    }
    out["edge_index"] = (
        np.concatenate(feeds["edge_index"], axis=1)
        if feeds["edge_index"]
        else np.zeros((2, 0), dtype=np.int64)
    )
    out["batch"] = np.concatenate(batch_index)
    out["graph_slots"] = np.zeros(len(items), dtype=np.float32)
    return out


def _is_fatal_runtime_error(exc: BaseException) -> bool:
    """Return ``True`` for OOM errors that must not be masked as invalid SMILES."""
    if isinstance(exc, MemoryError):
        return True
    if "torch" in sys.modules:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    return False


def _ensure_pandas_tools_stub() -> None:
    """Install a fallback stub only when ``rdkit.Chem.PandasTools`` fails on pandas 2.3+."""
    if "rdkit.Chem.PandasTools" in sys.modules:
        return
    try:
        import rdkit.Chem.PandasTools  # noqa: F401
    except (ImportError, AttributeError):
        stub = types.ModuleType("rdkit.Chem.PandasTools")
        sys.modules["rdkit.Chem.PandasTools"] = stub
        Chem.PandasTools = stub


def configure_cuda_allocator(device: str = "cuda") -> None:
    """Set ``expandable_segments:True`` before PyTorch initializes the CUDA allocator."""
    if not device.startswith("cuda"):
        return
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_initialized():
            return
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in conf:
        extra = "expandable_segments:True"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{conf},{extra}" if conf else extra


def _resolve_device(device: str) -> str:
    """Fall back to ``'cpu'`` when a CUDA device is requested but unavailable."""
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    return device


def _onnx_providers(device: str) -> list[str | tuple[str, dict[str, int | str]]]:
    """Build ONNX Runtime execution providers for *device* with strict fp32 math."""
    target = _resolve_device(str(device))
    if not target.startswith("cuda"):
        return ["CPUExecutionProvider"]

    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return ["CPUExecutionProvider"]

    _, _, idx_str = target.partition(":")
    device_id = int(idx_str) if idx_str else 0
    return [
        (
            "CUDAExecutionProvider",
            {
                "device_id": device_id,
                "use_tf32": 0,
                "arena_extend_strategy": "kSameAsRequested",
            },
        ),
        "CPUExecutionProvider",
    ]


class MinimolFeaturizer:
    """Compute 512D MiniMol fingerprints lazily via ``minimol-onnx``."""

    n_features = N_MINIMOL_FEATURES

    def __init__(
        self,
        batch_size: int = 512,
        device: str = "cuda",
        n_workers: int | None = None,
    ) -> None:
        self._model = None
        self._pool: ProcessPoolExecutor | None = None
        self.batch_size = batch_size
        self.device = str(device)
        self.n_workers = (
            min(_MINIMOL_DEFAULT_MAX_WORKERS, os.cpu_count() or 1)
            if n_workers is None
            else max(1, int(n_workers))
        )

    def close(self) -> None:
        """Shut down the persistent CPU featurization worker pool if active."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _ensure_pool(self) -> ProcessPoolExecutor:
        """Lazily start a ``spawn`` worker pool isolated from parent CUDA contexts."""
        assert self._model is not None
        if self._pool is None:
            pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_minimol_worker,
                initargs=(self._model.featurization_kwargs,),
            )
            atexit.register(_shutdown_executor_ref, weakref.ref(pool))
            self._pool = pool
        return self._pool

    def transform(self, smiles: list[str]) -> np.ndarray:
        """Featurize *smiles* into ``(n, 512)`` float32 features.

        Any rare molecule that fails graph construction receives ``NaN`` rows so
        a single degenerate decode cannot abort a search run.
        """
        if not smiles:
            return np.empty((0, self.n_features), dtype=np.float32)
        if self._model is None:
            configure_cuda_allocator(self.device)
            _ensure_pandas_tools_stub()
            from minimol_onnx import MinimolONNX

            self._model = MinimolONNX(
                batch_size=self.batch_size,
                providers=_onnx_providers(self.device),
            )
        if self.n_workers > 1 and len(smiles) >= _MINIMOL_PARALLEL_MIN_BATCH:
            return self._transform_parallel(smiles)
        try:
            return self._model(smiles)
        except Exception as exc:
            if _is_fatal_runtime_error(exc):
                raise
            return self._transform_fallback(smiles)

    def _transform_parallel(self, smiles: list[str]) -> np.ndarray:
        """Featurize *smiles* across spawned CPU workers and run ONNX in batch order."""
        assert self._model is not None
        pool = self._ensure_pool()
        n_chunks = min(self.n_workers, len(smiles))
        chunk_size = (len(smiles) + n_chunks - 1) // n_chunks
        chunks = [smiles[i : i + chunk_size] for i in range(0, len(smiles), chunk_size)]
        items = [
            item for sub in pool.map(_featurize_minimol_chunk, chunks) for item in sub
        ]

        out = np.full((len(smiles), self.n_features), np.nan, dtype=np.float32)
        good_idx: list[int] = []
        good_items: list[_GraphItem] = []
        for i, item in enumerate(items):
            if item is not None:
                good_idx.append(i)
                good_items.append(item)
        for start in range(0, len(good_items), self.batch_size):
            sub_idx = good_idx[start : start + self.batch_size]
            feeds = _collate_minimol_graphs(good_items[start : start + self.batch_size])
            out[sub_idx] = self._model.session.run(None, feeds)[0]
        return out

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
            except Exception as exc:
                if _is_fatal_runtime_error(exc):
                    raise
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


def load_tabpfn(path: str | Path, device: str = "cuda") -> TabPFNClassifier:
    """Load a joblib-persisted ``TabPFNClassifier`` onto *device* (falls back to CPU)."""
    if "SKB_DATA_DIRECTORY" not in os.environ:
        skb_home = Path.home() / "skrub_data"
        probe = skb_home if skb_home.exists() else Path.home()
        if not os.access(probe, os.W_OK):
            os.environ["SKB_DATA_DIRECTORY"] = "/tmp/skrub_data"
    configure_cuda_allocator(device)
    target_device = _resolve_device(device)
    model: TabPFNClassifier = joblib.load(path)
    model.inference_precision = "autocast"
    model.show_progress_bar = False
    if target_device != "cpu":
        move_model_to_device(model, target_device)
    return model


def predict_p_active(X: np.ndarray, model: TabPFNClassifier) -> np.ndarray:
    """Return ``P(active)`` in ``[0, 1]`` for feature matrix *X*."""
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and X.shape[1] != expected:
        raise ValueError(
            f"Feature dimension mismatch: got {X.shape[1]}, model expects {expected}"
        )
    if getattr(model, "show_progress_bar", False):
        model.show_progress_bar = False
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


@dataclass
class CappedBatchScore:
    """Full-batch aligned output of budget-capped oracle evaluation."""

    canonical: list[str | None]
    included_mask: np.ndarray
    objectives: np.ndarray
    p_active: np.ndarray
    oracle_mask: np.ndarray
    n_oracle_calls: int
    has_excluded: bool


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
        featurizer = MinimolFeaturizer(device=device)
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
        p_active = np.full(n, np.nan, dtype=np.float64)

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
                if not finite.all():
                    bad_pred = {out_canonical[i] for i in idx[~finite]}
                    for s in bad_pred:
                        if s is not None:
                            self.seen.discard(s)
                    for j, smi in enumerate(out_canonical):
                        if smi in bad_pred:
                            out_canonical[j] = None
                            valid_mask[j] = False
                            oracle_mask[j] = False
                good = idx[finite]
                objectives[good] = pa[finite]
                p_active[good] = pa[finite]
                for g, val in zip(good, pa[finite], strict=True):
                    smi_g = out_canonical[int(g)]
                    if smi_g is not None:
                        self.scores[smi_g] = float(val)

        # Return cached true P(active) for duplicate valid SMILES (0 oracle calls)
        for j in np.flatnonzero(valid_mask & ~oracle_mask):
            smi_d = out_canonical[int(j)]
            if smi_d is not None and smi_d in self.scores:
                cached = self.scores[smi_d]
                objectives[int(j)] = cached
                p_active[int(j)] = cached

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

    def score_capped(
        self, canonical: list[str | None], remaining_budget: int
    ) -> CappedBatchScore:
        """Score *canonical* charging at most *remaining_budget* oracle calls.

        If a novel molecule in a capped batch fails featurization or returns a
        non-finite prediction (charging 0 calls), excluded tail entries are
        topped up automatically until *remaining_budget* calls are charged or
        every entry in *canonical* has been evaluated.
        """
        n = len(canonical)
        out_canonical: list[str | None] = [None] * n
        included_mask = np.zeros(n, dtype=bool)
        objectives = np.full(n, INVALID_OBJECTIVE, dtype=np.float64)
        p_active = np.full(n, np.nan, dtype=np.float64)
        oracle_mask = np.zeros(n, dtype=bool)

        pending = list(range(n))
        calls_left = max(0, int(remaining_budget))
        while pending:
            sub_in = [canonical[i] for i in pending]
            capped_sub, sub_inc, _ = cap_novel_batch(sub_in, self.seen, calls_left)
            batch = self.score(capped_sub)

            pos = 0
            next_pending: list[int] = []
            for orig_i, inc in zip(pending, sub_inc, strict=True):
                if inc:
                    included_mask[orig_i] = True
                    out_canonical[orig_i] = batch.canonical[pos]
                    objectives[orig_i] = batch.objectives[pos]
                    p_active[orig_i] = batch.p_active[pos]
                    oracle_mask[orig_i] = batch.oracle_mask[pos]
                    pos += 1
                else:
                    next_pending.append(orig_i)

            calls_left -= batch.n_oracle_calls
            if not next_pending or calls_left <= 0:
                break
            pending = next_pending

        return CappedBatchScore(
            canonical=out_canonical,
            included_mask=included_mask,
            objectives=objectives,
            p_active=p_active,
            oracle_mask=oracle_mask,
            n_oracle_calls=int(oracle_mask.sum()),
            has_excluded=not bool(included_mask.all()),
        )
