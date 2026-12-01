"""Fit an oracle-free whitened PCA on 100k ChEMBL (GuacaMol) drug-like molecules.

Downloads the official GuacaMol (ChEMBL 24) training corpus, excludes all
molecules present in the GNEtolC oracle training set (0.0% overlap), verifies
ChemBed SELFIES vocabulary compatibility, encodes 100,000 molecules into
ChemBed's 256D latent space, and fits ``PCA(n_components=0.99, whiten=True)``.

Usage::

    uv run python scripts/fit_chembl_pca.py \
        --n-samples 100000 \
        --variance 0.99 \
        --out data/pca_chembl.joblib
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import selfies as sf
from chembed import mol_utils
from sklearn.decomposition import PCA
from tqdm import tqdm

from eva.chemistry import (
    canonicalize_smiles,
    load_forbidden_smiles,
    load_guacamol_smiles,
)
from eva.vae import MAX_SELFIES_TOKENS, ChemBedVAE


def _to_clean_selfies(
    smiles: str, vocab_set: set[str], forbidden_canonical: set[str]
) -> tuple[str, str] | None:
    """Standardize, canonicalize, exclude GNEtolC overlap, and convert to SELFIES."""
    try:
        std_smi = mol_utils.standardize_smiles(smiles)
        if not std_smi:
            return None
        can_smi = canonicalize_smiles(std_smi)
        if not can_smi or can_smi in forbidden_canonical:
            return None
        s = sf.encoder(can_smi)
        if not s or s.count("[") > MAX_SELFIES_TOKENS:
            return None
        if not all(tok in vocab_set for tok in sf.split_selfies(s)):
            return None
        return can_smi, s
    except Exception:
        return None


def main() -> None:
    """Download GuacaMol ChEMBL molecules, exclude GNEtolC overlaps, and fit whitened PCA."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-samples", type=int, default=100_000)
    p.add_argument("--variance", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--oracle-csv",
        type=Path,
        default=Path("data/predictor/predictor_training_data.csv"),
    )
    p.add_argument("--out", type=Path, default=Path("data/pca_chembl.joblib"))
    args = p.parse_args()

    t0 = time.perf_counter()
    print("1. Loading GNEtolC oracle training set to build strict exclusion set...")
    forbidden = load_forbidden_smiles(args.oracle_csv)
    print(f"   Excluded canonical/raw GNEtolC SMILES: {len(forbidden):,}")

    print("2. Loading official GuacaMol (ChEMBL 24) training SMILES from HF Hub...")
    chembl_lines = load_guacamol_smiles()
    print(f"   Loaded {len(chembl_lines):,} ChEMBL (GuacaMol) SMILES.")

    print(f"3. Loading ChemBed VAE on {args.device}...")
    vae = ChemBedVAE(device=args.device, pca_path=None)
    vocab_set = vae.vocab

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(chembl_lines))

    clean_selfies: list[str] = []
    seen_canonical: set[str] = set()
    n_overlap = 0
    n_skipped = 0

    print(
        f"4. Selecting {args.n_samples:,} standardized, non-overlapping ChEMBL molecules..."
    )
    with tqdm(total=args.n_samples, desc="Filtering ChEMBL", unit="mol") as pbar:
        for idx in perm:
            if len(clean_selfies) >= args.n_samples:
                break
            raw_smi = chembl_lines[int(idx)]
            if raw_smi in forbidden:
                n_overlap += 1
                continue
            res = _to_clean_selfies(raw_smi, vocab_set, forbidden)
            if res is None:
                n_skipped += 1
                continue
            can_smi, s = res
            if can_smi in seen_canonical:
                continue
            seen_canonical.add(can_smi)
            clean_selfies.append(s)
            pbar.update(1)

    print(
        f"   Selected {len(clean_selfies):,} unique ChEMBL molecules "
        f"(excluded GNEtolC overlaps={n_overlap:,}, skipped={n_skipped:,})."
    )

    print("5. Encoding molecules into ChemBed 256D latent space...")
    embeddings = vae.encode_selfies(clean_selfies, batch_size=args.batch_size)

    print(f"6. Fitting whitened PCA (variance={args.variance})...")
    pca = PCA(n_components=args.variance, whiten=True, random_state=args.seed)
    pca.fit(embeddings)

    explained = float(pca.explained_variance_ratio_.sum())
    print(
        f"   PCA components: {pca.n_components_} / {vae.raw_latent_dim} "
        f"({explained:.2%} variance explained)"
    )
    print(f"   ||pca.mean_||: {np.linalg.norm(pca.mean_):.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca, args.out)
    print(
        f"7. Saved ChEMBL whitened PCA to {args.out} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
