"""Build an oracle-free, unlabeled ChEMBL latent initialization pool in pca_chembl space.

Downloads the official GuacaMol (ChEMBL 24) training corpus (``katielink/GuacaMol``,
``guacamol_v1_train.smiles``), excludes 100% of molecules present in the GNEtolC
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
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import selfies as sf
from chembed import mol_utils
from rdkit import Chem
from rdkit.Chem import QED, Descriptors, Lipinski, rdMolDescriptors
from tqdm import tqdm

from eva.chemistry import (
    canonicalize_smiles,
    circle_metrics,
    generic_scaffold,
    load_forbidden_smiles,
    load_guacamol_smiles,
)
from eva.vae import MAX_SELFIES_TOKENS, ChemBedVAE

ACID_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
SULF_SMARTS = Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]")
UREA_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]")
AMIDE_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]")


def _to_clean_smiles(
    smiles: str, vocab_set: set[str], forbidden: set[str]
) -> str | None:
    """Standardize, canonicalize, exclude GNEtolC overlap, and check SELFIES vocab."""
    try:
        std_smi = mol_utils.standardize_smiles(smiles)
        if not std_smi:
            return None
        can_smi = canonicalize_smiles(std_smi)
        if not can_smi or can_smi in forbidden:
            return None
        s = sf.encoder(can_smi)
        if not s or s.count("[") > MAX_SELFIES_TOKENS:
            return None
        if not all(tok in vocab_set for tok in sf.split_selfies(s)):
            return None
        return can_smi
    except Exception:
        return None


def _characterize_pool(
    smiles_list: list[str], z_pool: np.ndarray, seed: int
) -> dict[str, object]:
    """Compute physicochemical, functional-group, scaffold, and latent statistics."""
    mws, logps, qeds, tpsas, ar_rings, rings = [], [], [], [], [], []
    n_acid = n_sulf = n_urea = n_amide = n_hetero = 0
    scaffolds: set[str] = set()

    for smi in smiles_list:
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
    rng = np.random.default_rng(seed)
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
    p.add_argument("--n-samples", type=int, default=30_000)
    p.add_argument("--batch-size", type=int, default=512)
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
    print("1. Loading GNEtolC oracle training set for strict 0% overlap exclusion...")
    forbidden = load_forbidden_smiles(args.oracle_csv)
    print(f"   Excluded SMILES: {len(forbidden):,}")

    print("2. Loading GuacaMol (ChEMBL 24) training SMILES...")
    chembl_lines = load_guacamol_smiles()

    print(f"3. Loading ChemBed VAE ({args.pca_path}) on {args.device}...")
    vae = ChemBedVAE(device=args.device, pca_path=args.pca_path)
    vocab_set = vae.vocab

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(chembl_lines))

    clean_smiles: list[str] = []
    seen: set[str] = set()
    n_overlap = 0
    n_skipped = 0
    with tqdm(total=args.n_samples, desc="Selecting ChEMBL pool", unit="mol") as pbar:
        for idx in perm:
            if len(clean_smiles) >= args.n_samples:
                break
            raw = chembl_lines[int(idx)]
            if raw in forbidden:
                n_overlap += 1
                continue
            can = _to_clean_smiles(raw, vocab_set, forbidden)
            if can is None:
                n_skipped += 1
                continue
            if can in seen:
                continue
            seen.add(can)
            clean_smiles.append(can)
            pbar.update(1)

    print(
        f"4. Encoding {len(clean_smiles):,} molecules into {vae.latent_dim}D PCA space..."
    )
    z_pool = vae.encode(clean_smiles, batch_size=args.batch_size).astype(np.float32)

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
