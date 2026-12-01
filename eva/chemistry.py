"""SMILES canonicalization, Murcko scaffolds, #Circles metrics, and ChEMBL helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol, MakeScaffoldGeneric
from rdkit.rdBase import DisableLog

DisableLog("rdApp.*")

CIRCLE_DISTANCE_THRESHOLD: float = 0.75
"""Default Tanimoto distance cutoff ``t`` for ``#Circles`` (Xie et al., ICLR 2023)."""

NOVELTY_SIM_THRESHOLD: float = 0.65
"""Max ECFP4 Tanimoto similarity to training actives for a hit to count as novel."""

CIRCLE_SHUFFLE_TRIALS: int = 50
"""Number of random permutations used to approximate maximum-packing ``#Circles``."""

CIRCLE_SHUFFLE_SEED: int = 42
"""Deterministic RNG seed for ``max_circles`` shuffle trials."""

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
        if not canonical or Chem.MolFromSmiles(canonical) is None:
            return None
        return canonical
    except Exception:
        return None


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
    try:
        generic = Chem.MolToSmiles(MakeScaffoldGeneric(scaffold))
    except Exception:
        pass
    return generic


def load_training_active_fps(train_csv: str | Path) -> list[Any]:
    """Load ECFP4 fingerprints of active molecules from the oracle training CSV.

    Used strictly for post-run novelty evaluation (never during search).
    """
    df = pd.read_csv(train_csv)
    smi_col = "SMILES" if "SMILES" in df.columns else "standardized_smiles"
    tgt_col = "target" if "target" in df.columns else "antimicrobial_activity"
    actives = df[df[tgt_col] == 1][smi_col].dropna().tolist()
    gen = morgan_generator()
    return [
        gen.GetFingerprint(mol)
        for s in actives
        if (mol := Chem.MolFromSmiles(s)) is not None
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


def max_circles(
    fps: Sequence[Any],
    distance_threshold: float = CIRCLE_DISTANCE_THRESHOLD,
    n_shuffle_trials: int = CIRCLE_SHUFFLE_TRIALS,
    shuffle_seed: int = CIRCLE_SHUFFLE_SEED,
) -> int:
    """Approximate maximum packing ``#Circles(t)`` over input order + random shuffles."""
    if not fps:
        return 0
    best = len(greedy_circle_indices(fps, distance_threshold=distance_threshold))
    if len(fps) <= 1 or n_shuffle_trials <= 0:
        return best

    max_sim = 1.0 - float(distance_threshold)
    bulk_sim = DataStructs.BulkTanimotoSimilarity
    rng = np.random.default_rng(shuffle_seed)
    n_items = len(fps)
    for _ in range(n_shuffle_trials):
        perm = rng.permutation(n_items).tolist()
        centers: list[Any] = []
        for idx in perm:
            fp = fps[idx]
            if not centers or max(bulk_sim(fp, centers)) < max_sim:
                centers.append(fp)
        if len(centers) > best:
            best = len(centers)
    return best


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


def load_forbidden_smiles(oracle_csv: Path) -> set[str]:
    """Return raw and RDKit-canonicalized SMILES from the oracle training CSV."""
    df = pd.read_csv(oracle_csv)
    smi_col = "SMILES" if "SMILES" in df.columns else "standardized_smiles"
    forbidden: set[str] = set()
    for s in df[smi_col].dropna().tolist():
        forbidden.add(s)
        can = canonicalize_smiles(s)
        if can:
            forbidden.add(can)
    return forbidden


def load_guacamol_smiles(
    repo_id: str = "katielink/GuacaMol",
    filename: str = "guacamol_v1_train.smiles",
) -> list[str]:
    """Download (or load cached) GuacaMol ChEMBL 24 training SMILES from HF Hub."""
    from huggingface_hub import hf_hub_download

    smiles_path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset"
    )
    with open(smiles_path) as f:
        return [line.strip() for line in f if line.strip()]
