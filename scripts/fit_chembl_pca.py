"""Fit an oracle-free whitened PCA on 100k ChEMBL (GuacaMol) drug-like molecules.

Downloads the official GuacaMol (ChEMBL 24) training corpus, excludes all
molecules present in the oracle training set (0.0% overlap), verifies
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from eva.chemistry import (  # noqa: E402
    load_forbidden_smiles,
    load_guacamol_smiles,
    select_clean_chembl,
)
from eva.vae import MAX_SELFIES_TOKENS, ChemBedVAE  # noqa: E402


def main() -> None:
    """Download GuacaMol ChEMBL molecules, exclude training overlaps, and fit whitened PCA."""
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
    print("1. Loading oracle training set to build strict exclusion set...")
    forbidden = load_forbidden_smiles(args.oracle_csv)
    print(f"   Excluded canonical/raw training SMILES: {len(forbidden):,}")

    print("2. Loading official GuacaMol (ChEMBL 24) training SMILES from HF Hub...")
    chembl_lines = load_guacamol_smiles()
    print(f"   Loaded {len(chembl_lines):,} ChEMBL (GuacaMol) SMILES.")

    print(f"3. Loading ChemBed VAE on {args.device}...")
    vae = ChemBedVAE(device=args.device, pca_path=None)

    print(
        f"4. Selecting {args.n_samples:,} standardized, non-overlapping ChEMBL molecules..."
    )
    _, clean_selfies, n_overlap, n_skipped = select_clean_chembl(
        chembl_lines,
        vae.vocab,
        forbidden,
        n_samples=args.n_samples,
        seed=args.seed,
        max_tokens=MAX_SELFIES_TOKENS,
        desc="Filtering ChEMBL",
    )
    print(
        f"   Selected {len(clean_selfies):,} unique ChEMBL molecules "
        f"(excluded training overlaps={n_overlap:,}, skipped={n_skipped:,})."
    )

    print("5. Encoding molecules into ChemBed 256D latent space...")
    embeddings = vae.encode_selfies(clean_selfies, batch_size=args.batch_size)
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Non-finite embedding produced while encoding ChEMBL corpus")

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
