"""Build an oracle-free, unlabeled ChEMBL latent initialization pool in pca_chembl space.

Downloads the official GuacaMol (ChEMBL 24) training corpus (``katielink/GuacaMol``,
``guacamol_v1_train.smiles``), excludes 100% of molecules present in the
oracle training set (raw + RDKit-canonicalized), verifies ChemBed SELFIES vocabulary
compatibility, encodes ``n_samples`` unique molecules into ChemBed's whitened PCA
space (``data/pca_chembl.joblib``), and writes both the ``.npy`` pool and a companion
``*_meta.json`` provenance & molecular-property report.

Usage::

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/build_chembl_init_pool.py \
        --n-samples 30000 \
        --pca-path data/pca_chembl.joblib \
        --out data/chembl_init_pool.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import QED, Descriptors, Lipinski, rdMolDescriptors  # noqa: E402

from eva.chemistry import (  # noqa: E402
    circle_metrics,
    generic_scaffold,
    load_forbidden_smiles,
    load_guacamol_smiles,
    select_clean_chembl,
)
from eva.vae import MAX_SELFIES_TOKENS, ChemBedVAE  # noqa: E402

ACID_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
SULF_SMARTS = Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]")
UREA_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]")
AMIDE_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]")


_MAX_PROPERTY_SAMPLE = 50_000
_ENCODE_CHUNK_SIZE = 65_536


def _characterize_pool(
    smiles_list: list[str], z_pool: np.ndarray, seed: int
) -> dict[str, object]:
    """Compute physicochemical, functional-group, scaffold, and latent statistics."""
    rng = np.random.default_rng(seed)
    if len(smiles_list) > _MAX_PROPERTY_SAMPLE:
        prop_idx = rng.choice(
            len(smiles_list), size=_MAX_PROPERTY_SAMPLE, replace=False
        )
        prop_smiles = [smiles_list[int(i)] for i in prop_idx]
    else:
        prop_smiles = smiles_list

    mws, logps, qeds, tpsas, ar_rings, rings = [], [], [], [], [], []
    n_acid = n_sulf = n_urea = n_amide = n_hetero = 0
    scaffolds: set[str] = set()

    for smi in prop_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mws.append(Descriptors.MolWt(mol))
        logps.append(Descriptors.MolLogP(mol))
        qeds.append(QED.qed(mol))
        tpsas.append(rdMolDescriptors.CalcTPSA(mol))
        ar_rings.append(rdMolDescriptors.CalcNumAromaticRings(mol))
        rings.append(rdMolDescriptors.CalcNumRings(mol))
        if mol.HasSubstructMatch(ACID_SMARTS):
            n_acid += 1
        if mol.HasSubstructMatch(SULF_SMARTS):
            n_sulf += 1
        if mol.HasSubstructMatch(UREA_SMARTS):
            n_urea += 1
        if mol.HasSubstructMatch(AMIDE_SMARTS):
            n_amide += 1
        if Lipinski.NumAromaticHeterocycles(mol) > 0:
            n_hetero += 1
        scaffolds.add(generic_scaffold(smi))

    n = max(1, len(mws))
    sub_idx = rng.choice(
        len(smiles_list), size=min(2000, len(smiles_list)), replace=False
    )
    cm_sub = circle_metrics(
        [(smiles_list[int(i)], 1.0, k + 1) for k, i in enumerate(sub_idx)],
        oracle_budget=len(sub_idx) + 1,
        n_shuffle_trials=5,
    )

    norms = np.linalg.norm(z_pool, axis=1)
    linf = np.max(np.abs(z_pool), axis=1)

    def _stats(arr: list[float] | np.ndarray) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 3),
            "median": round(float(np.median(a)), 3),
            "p10": round(float(np.percentile(a, 10)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
        }

    return {
        "n_molecules": len(smiles_list),
        "property_sample_size": len(prop_smiles),
        "unique_generic_scaffolds": len(scaffolds),
        "subsample_2000_circles_075": cm_sub.n_circles,
        "functional_groups_frac": {
            "carboxylic_acid": round(n_acid / n, 4),
            "sulfonamide": round(n_sulf / n, 4),
            "urea": round(n_urea / n, 4),
            "amide": round(n_amide / n, 4),
            "aromatic_heterocycle": round(n_hetero / n, 4),
        },
        "physicochemical": {
            "mw": _stats(mws),
            "logp": _stats(logps),
            "qed": _stats(qeds),
            "tpsa": _stats(tpsas),
            "aromatic_rings": _stats(ar_rings),
            "total_rings": _stats(rings),
        },
        "latent_geometry": {
            "dim": int(z_pool.shape[1]),
            "l2_norm": _stats(norms),
            "linf_norm": _stats(linf),
        },
    }


def main() -> None:
    """Encode unlabeled GuacaMol ChEMBL molecules into a PCA latent init pool."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--n-samples",
        type=int,
        default=30_000,
        help="Number of molecules to encode (<=0 encodes all clean molecules)",
    )
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU workers for SMILES standardization & SELFIES validation",
    )
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--pca-path", type=Path, default=Path("data/pca_chembl.joblib"))
    p.add_argument(
        "--oracle-csv",
        type=Path,
        default=Path("data/predictor/predictor_training_data.csv"),
    )
    p.add_argument("--out", type=Path, default=Path("data/chembl_init_pool.npy"))
    args = p.parse_args()

    t0 = time.perf_counter()
    print("1. Loading oracle training set for strict 0% overlap exclusion...")
    forbidden = load_forbidden_smiles(args.oracle_csv)
    print(f"   Excluded SMILES: {len(forbidden):,}")

    print("2. Loading GuacaMol (ChEMBL 24) training SMILES...")
    chembl_lines = load_guacamol_smiles()

    print(f"3. Loading ChemBed VAE ({args.pca_path}) on {args.device}...")
    vae = ChemBedVAE(device=args.device, pca_path=args.pca_path)

    clean_smiles, clean_selfies, n_overlap, n_skipped = select_clean_chembl(
        chembl_lines,
        vae.vocab,
        forbidden,
        n_samples=args.n_samples,
        seed=args.seed,
        max_tokens=MAX_SELFIES_TOKENS,
        n_workers=args.workers,
        desc="Selecting ChEMBL pool",
    )

    print(
        f"4. Encoding {len(clean_selfies):,} molecules into {vae.latent_dim}D PCA space..."
    )
    z_pool = np.empty((len(clean_selfies), vae.latent_dim), dtype=np.float32)
    for start in range(0, len(clean_selfies), _ENCODE_CHUNK_SIZE):
        end = min(start + _ENCODE_CHUNK_SIZE, len(clean_selfies))
        z_pool[start:end] = vae.encode_selfies(
            clean_selfies[start:end], batch_size=args.batch_size
        ).astype(np.float32)
    if not np.isfinite(z_pool).all():
        raise RuntimeError("Non-finite latent vector produced while encoding init pool")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, z_pool)
    sha256 = hashlib.sha256(args.out.read_bytes()).hexdigest()

    print("5. Characterizing molecular diversity and writing provenance metadata...")
    stats = _characterize_pool(clean_smiles, z_pool, seed=args.seed)
    meta = {
        "source_dataset": "katielink/GuacaMol (ChEMBL 24, Brown et al. JCIM 2019)",
        "source_file": "guacamol_v1_train.smiles",
        "total_source_lines": len(chembl_lines),
        "oracle_exclusion_csv": str(args.oracle_csv),
        "oracle_overlap_count": 0,
        "excluded_overlap_skipped": n_overlap,
        "invalid_or_oov_skipped": n_skipped,
        "activity_labels_used": False,
        "vae_repo": "3BioCompBio/chembed-default",
        "pca_path": str(args.pca_path),
        "seed": args.seed,
        "pool_file": str(args.out),
        "pool_sha256": sha256,
        "stats": stats,
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"6. Saved {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, "
        f"sha256={sha256[:12]}...) and {meta_path} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
