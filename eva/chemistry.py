"""SMILES canonicalization, Murcko scaffolds, #Circles metrics, and ChEMBL helpers."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol, MakeScaffoldGeneric
from rdkit.rdBase import DisableLog
from tqdm import tqdm

DisableLog("rdApp.*")

CIRCLE_DISTANCE_THRESHOLD: float = 0.75
"""Default Tanimoto distance cutoff ``t`` for ``#Circles`` (Xie et al., ICLR 2023)."""

NOVELTY_SIM_THRESHOLD: float = 0.65
"""Max ECFP4 Tanimoto similarity to training actives for a hit to count as novel."""

CIRCLE_SHUFFLE_TRIALS: int = 50
"""Number of random permutations used to approximate maximum-packing ``#Circles``."""

CIRCLE_SHUFFLE_SEED: int = 42
"""Deterministic RNG seed for ``max_circles`` shuffle trials."""

MAX_CHEMBL_SELFIES_TOKENS: int = 200
"""Maximum SELFIES token count accepted when filtering unlabeled ChEMBL molecules."""

_SMILES_COLUMNS = ("SMILES", "standardized_smiles")
_TARGET_COLUMNS = ("target", "antimicrobial_activity")
_MORGAN_GEN = None


def morgan_generator():
    """Lazily initialize the ECFP4 (radius=2, 2048-bit) Morgan generator."""
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _MORGAN_GEN


def canonicalize_smiles(smiles: str) -> str | None:
    """Return round-trip-valid, radical-free canonical SMILES for *smiles*, or ``None``."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Descriptors.NumRadicalElectrons(mol) > 0:
        return None
    try:
        canonical = Chem.MolToSmiles(mol)
    except Exception:
        return None
    if not canonical or Chem.MolFromSmiles(canonical) is None:
        return None
    return canonical


def generic_scaffold(smiles: str) -> str:
    """Return canonical SMILES of the generic Murcko scaffold.

    Acyclic molecules return ``"acyclic"``; parse or valence failures return
    ``"invalid"``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "invalid"
    try:
        scaffold = GetScaffoldForMol(mol)
    except Exception:
        return "invalid"
    if not scaffold or not scaffold.GetRingInfo().NumRings():
        return "acyclic"
    generic = Chem.MolToSmiles(scaffold)
    with suppress(Exception):
        generic = Chem.MolToSmiles(MakeScaffoldGeneric(scaffold))
    return generic


def _resolve_csv_column(
    df: pd.DataFrame, candidates: tuple[str, ...], label: str, csv_path: str | Path
) -> str:
    """Return the first column from *candidates* present in *df*, or raise ``ValueError``."""
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        raise ValueError(
            f"No {label} column in {csv_path}; expected one of {candidates}"
        )
    return col


def read_activity_csv(csv_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Load non-null SMILES strings and binary activity labels from *csv_path*."""
    df = pd.read_csv(csv_path)
    smi_col = _resolve_csv_column(df, _SMILES_COLUMNS, "SMILES", csv_path)
    tgt_col = _resolve_csv_column(df, _TARGET_COLUMNS, "target", csv_path)
    clean = df[[smi_col, tgt_col]].dropna()
    return clean[smi_col].tolist(), clean[tgt_col].to_numpy()


def load_training_active_fps(train_csv: str | Path) -> list[Any]:
    """Load ECFP4 fingerprints of active molecules from the oracle training CSV.

    Used strictly for post-run novelty evaluation (never during search).
    """
    smiles, targets = read_activity_csv(train_csv)
    gen = morgan_generator()
    return [
        gen.GetFingerprint(mol)
        for s, t in zip(smiles, targets, strict=True)
        if t == 1 and (mol := Chem.MolFromSmiles(s)) is not None
    ]


@dataclass(frozen=True)
class CircleMetrics:
    """``#Circles(0.75)`` diversity metrics (primary: novel hits; secondary: all hits)."""

    novel_circles: int = 0
    novel_circles_08: int = 0
    n_novel_hits: int = 0
    n_circles: int = 0
    n_circles_max: int = 0


def greedy_circle_indices(
    fps: Sequence[Any],
    distance_threshold: float = CIRCLE_DISTANCE_THRESHOLD,
    limit: int | None = None,
) -> list[int]:
    """Return indices of greedily selected sphere-exclusion circle centers.

    Parameters
    ----------
    fps : sequence of RDKit fingerprints
        Fingerprints in priority order (e.g. descending ``P(active)``).
    distance_threshold : float, default=0.75
        Minimum pairwise Tanimoto distance ``d = 1 - sim > t`` between centers.
    limit : int, optional
        Stop once this many circle centers have been selected.
    """
    max_sim = 1.0 - float(distance_threshold)
    bulk_sim = DataStructs.BulkTanimotoSimilarity
    centers: list[Any] = []
    chosen: list[int] = []
    for idx, fp in enumerate(fps):
        if not centers or max(bulk_sim(fp, centers)) < max_sim:
            centers.append(fp)
            chosen.append(idx)
            if limit is not None and len(centers) >= limit:
                break
    return chosen


def best_circle_indices(
    fps: Sequence[Any],
    distance_threshold: float = CIRCLE_DISTANCE_THRESHOLD,
    n_shuffle_trials: int = CIRCLE_SHUFFLE_TRIALS,
    shuffle_seed: int = CIRCLE_SHUFFLE_SEED,
) -> list[int]:
    """Return circle-center indices achieving the largest packing over input + shuffles."""
    if not fps:
        return []
    best = greedy_circle_indices(fps, distance_threshold=distance_threshold)
    if len(fps) <= 1 or n_shuffle_trials <= 0:
        return best

    max_sim = 1.0 - float(distance_threshold)
    bulk_sim = DataStructs.BulkTanimotoSimilarity
    rng = np.random.default_rng(shuffle_seed)
    n_items = len(fps)
    for _ in range(n_shuffle_trials):
        perm = rng.permutation(n_items).tolist()
        centers: list[Any] = []
        trial_idx: list[int] = []
        for idx in perm:
            fp = fps[idx]
            if not centers or max(bulk_sim(fp, centers)) < max_sim:
                centers.append(fp)
                trial_idx.append(idx)
        if len(trial_idx) > len(best):
            best = sorted(trial_idx)
    return best


def max_circles(
    fps: Sequence[Any],
    distance_threshold: float = CIRCLE_DISTANCE_THRESHOLD,
    n_shuffle_trials: int = CIRCLE_SHUFFLE_TRIALS,
    shuffle_seed: int = CIRCLE_SHUFFLE_SEED,
) -> int:
    """Approximate maximum packing ``#Circles(t)`` over input order + random shuffles."""
    return len(
        best_circle_indices(
            fps,
            distance_threshold=distance_threshold,
            n_shuffle_trials=n_shuffle_trials,
            shuffle_seed=shuffle_seed,
        )
    )


def circle_metrics(
    hits: Iterable[tuple[str, float, int]],
    oracle_budget: int,
    *,
    train_fps: Sequence[Any] | None = None,
    distance_threshold: float = CIRCLE_DISTANCE_THRESHOLD,
    novelty_sim_max: float = NOVELTY_SIM_THRESHOLD,
    n_shuffle_trials: int = CIRCLE_SHUFFLE_TRIALS,
    shuffle_seed: int = CIRCLE_SHUFFLE_SEED,
) -> CircleMetrics:
    """Compute novel (primary) and unfiltered ``#Circles(t)`` up to *oracle_budget*.

    Parameters
    ----------
    hits : iterable of ``(smiles, p_active, oracle_call)``
        Active molecules (e.g. ``P(active) >= 0.6``) and their discovery call index.
    oracle_budget : int
        Total oracle-call budget ``B``; hits with ``oracle_call > B`` are excluded.
    train_fps : sequence of RDKit fingerprints, optional
        Training active fingerprints for novelty filtering (``max Tc <= novelty_sim_max``).
        When omitted or empty, all valid hits count as novel.
    distance_threshold : float, default=0.75
        Minimum pairwise Tanimoto distance ``d = 1 - sim > t`` between circle centers.
    novelty_sim_max : float, default=0.65
        Maximum nearest-neighbor Tanimoto similarity to *train_fps* for a novel hit.
    n_shuffle_trials : int, default=50
        Number of random shuffles to approximate maximum packing (MIS) circles.
    shuffle_seed : int, default=42
        Seed for shuffle permutations.
    """
    if oracle_budget <= 0:
        return CircleMetrics()

    gen = morgan_generator()
    items: list[tuple[float, int, Any]] = []
    for smi, pa, call in hits:
        if int(call) > oracle_budget:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        items.append((float(pa), int(call), gen.GetFingerprint(mol)))

    if not items:
        return CircleMetrics()

    items.sort(key=lambda x: (-x[0], x[1]))
    fps_all = [it[2] for it in items]

    n_circles = len(
        greedy_circle_indices(fps_all, distance_threshold=distance_threshold)
    )
    n_circles_max = max_circles(
        fps_all,
        distance_threshold=distance_threshold,
        n_shuffle_trials=n_shuffle_trials,
        shuffle_seed=shuffle_seed,
    )

    if train_fps:
        bulk_sim = DataStructs.BulkTanimotoSimilarity
        novel_items = [
            it for it in items if max(bulk_sim(it[2], train_fps)) <= novelty_sim_max
        ]
        novel_fps = [it[2] for it in novel_items]
        novel_08_fps = [it[2] for it in novel_items if it[0] >= 0.8]
        novel_circles = max_circles(
            novel_fps,
            distance_threshold=distance_threshold,
            n_shuffle_trials=n_shuffle_trials,
            shuffle_seed=shuffle_seed,
        )
    else:
        novel_fps = fps_all
        novel_08_fps = [it[2] for it in items if it[0] >= 0.8]
        novel_circles = n_circles_max

    novel_circles_08 = max_circles(
        novel_08_fps,
        distance_threshold=distance_threshold,
        n_shuffle_trials=n_shuffle_trials,
        shuffle_seed=shuffle_seed,
    )

    return CircleMetrics(
        novel_circles=novel_circles,
        novel_circles_08=novel_circles_08,
        n_novel_hits=len(novel_fps),
        n_circles=n_circles,
        n_circles_max=n_circles_max,
    )


def load_forbidden_smiles(oracle_csv: str | Path) -> set[str]:
    """Return raw and RDKit-canonicalized SMILES from the oracle training CSV."""
    df = pd.read_csv(oracle_csv)
    smi_col = _resolve_csv_column(df, _SMILES_COLUMNS, "SMILES", oracle_csv)
    forbidden: set[str] = set()
    for s in df[smi_col].dropna().tolist():
        forbidden.add(s)
        can = canonicalize_smiles(s)
        if can:
            forbidden.add(can)
    return forbidden


def run_with_hf_offline_fallback[T](loader: Callable[[], T]) -> T:
    """Invoke *loader*, retrying in ``HF_HUB_OFFLINE=1`` mode if Hub access fails."""
    try:
        return loader()
    except Exception:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise
        os.environ["HF_HUB_OFFLINE"] = "1"
        import huggingface_hub.constants

        huggingface_hub.constants.HF_HUB_OFFLINE = True
        return loader()


def load_guacamol_smiles(
    repo_id: str = "katielink/GuacaMol",
    filename: str = "guacamol_v1_train.smiles",
) -> list[str]:
    """Download (or load cached) GuacaMol ChEMBL 24 training SMILES from HF Hub."""
    from huggingface_hub import hf_hub_download

    smiles_path = run_with_hf_offline_fallback(
        lambda: hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    )
    with Path(smiles_path).open() as f:
        return [line.strip() for line in f if line.strip()]


def _clean_chembl_one(
    raw_smi: str,
    vocab_set: set[str],
    forbidden: set[str],
    max_tokens: int,
) -> tuple[int, str, str]:
    """Classify and standardize one ChEMBL SMILES (``0=ok``, ``1=overlap``, ``2=skip``)."""
    import selfies as sf
    from chembed import mol_utils

    if raw_smi in forbidden:
        return 1, "", ""
    try:
        std_smi = mol_utils.standardize_smiles(raw_smi)
        if not std_smi:
            return 2, "", ""
        can_smi = canonicalize_smiles(std_smi)
        if not can_smi:
            return 2, "", ""
        if can_smi in forbidden:
            return 1, "", ""
        s = sf.encoder(can_smi)
        if (
            not s
            or s.count("[") > max_tokens
            or not all(tok in vocab_set for tok in sf.split_selfies(s))
        ):
            return 2, "", ""
    except Exception:
        return 2, "", ""
    return 0, can_smi, s


_WORKER_STATE: tuple[set[str], set[str], int] | None = None


def _init_clean_chembl_worker(
    vocab_set: set[str], forbidden: set[str], max_tokens: int
) -> None:
    """Initialize read-only vocabulary and exclusion sets once per worker process."""
    global _WORKER_STATE
    _WORKER_STATE = (vocab_set, forbidden, max_tokens)


def _clean_chembl_chunk(raw_chunk: list[str]) -> list[tuple[int, str, str]]:
    """Standardize and SELFIES-validate a chunk of raw ChEMBL SMILES in a subprocess."""
    assert _WORKER_STATE is not None
    vocab_set, forbidden, max_tokens = _WORKER_STATE
    return [
        _clean_chembl_one(raw_smi, vocab_set, forbidden, max_tokens)
        for raw_smi in raw_chunk
    ]


def select_clean_chembl(
    chembl_lines: Sequence[str],
    vocab_set: set[str],
    forbidden: set[str],
    *,
    n_samples: int | None,
    seed: int,
    max_tokens: int = MAX_CHEMBL_SELFIES_TOKENS,
    n_workers: int = 1,
    desc: str = "Filtering ChEMBL",
) -> tuple[list[str], list[str], int, int]:
    """Select *n_samples* (or all when ``<= 0`` / ``None``) clean non-overlapping molecules.

    Returns ``(clean_smiles, clean_selfies, n_overlap, n_skipped)``.
    """
    target = (
        len(chembl_lines)
        if n_samples is None or n_samples <= 0
        else min(int(n_samples), len(chembl_lines))
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(chembl_lines))

    clean_smiles: list[str] = []
    clean_selfies: list[str] = []
    seen_canonical: set[str] = set()
    n_overlap = 0
    n_skipped = 0

    with tqdm(total=target, desc=desc, unit="mol") as pbar:
        if n_workers <= 1 or len(chembl_lines) < 4096:
            for idx in perm:
                if len(clean_smiles) >= target:
                    break
                status, can_smi, s = _clean_chembl_one(
                    chembl_lines[int(idx)], vocab_set, forbidden, max_tokens
                )
                if status == 1:
                    n_overlap += 1
                    continue
                if status == 2:
                    n_skipped += 1
                    continue
                if can_smi in seen_canonical:
                    continue
                seen_canonical.add(can_smi)
                clean_smiles.append(can_smi)
                clean_selfies.append(s)
                pbar.update(1)
        else:
            chunk_size = 8192
            ordered_raw = [chembl_lines[int(i)] for i in perm]
            chunks = [
                ordered_raw[s : s + chunk_size]
                for s in range(0, len(ordered_raw), chunk_size)
            ]
            with ProcessPoolExecutor(
                max_workers=int(n_workers),
                initializer=_init_clean_chembl_worker,
                initargs=(vocab_set, forbidden, max_tokens),
            ) as pool:
                for res_chunk in pool.map(_clean_chembl_chunk, chunks):
                    for status, can_smi, s in res_chunk:
                        if status == 1:
                            n_overlap += 1
                            continue
                        if status == 2:
                            n_skipped += 1
                            continue
                        if can_smi in seen_canonical:
                            continue
                        seen_canonical.add(can_smi)
                        clean_smiles.append(can_smi)
                        clean_selfies.append(s)
                        pbar.update(1)
                        if len(clean_smiles) >= target:
                            break
                    if len(clean_smiles) >= target:
                        break

    return clean_smiles, clean_selfies, n_overlap, n_skipped
