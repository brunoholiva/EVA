r"""Train a TabPFN v3.5 classifier on MiniMol molecular fingerprints.

Usage::

    uv run python scripts/train_tabpfn.py \
        --csv data/predictor/predictor_training_data.csv \
        --out data/predictor/tabpfn_minimol.joblib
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
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402

from eva.chemistry import read_activity_csv  # noqa: E402
from eva.oracle import MinimolFeaturizer, move_model_to_device  # noqa: E402


def main() -> None:
    """Featurize training molecules (or load cached arrays) and fit TabPFN v3.5."""
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="Training CSV with SMILES and target")
    src.add_argument(
        "--features-dir", type=Path, help="Dir with X_train.npy/y_train.npy"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output joblib path")
    parser.add_argument(
        "--device", default="cuda", help="Torch/ONNX device (default: cuda)"
    )
    args = parser.parse_args()

    if args.features_dir is not None:
        X = np.load(args.features_dir / "X_train.npy")
        y = np.load(args.features_dir / "y_train.npy")
    else:
        smiles, y = read_activity_csv(args.csv)
        print(f"Computing MiniMol fingerprints for {len(smiles):,} molecules...")
        X = MinimolFeaturizer(device=args.device).transform(smiles)

    n_pos = int(y.sum())
    print(
        f"Dataset: {len(y):,} molecules ({n_pos:,} pos, {len(y) - n_pos:,} neg), X={X.shape}"
    )

    t0 = time.perf_counter()
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5,
        device=args.device,
        random_state=42,
        fit_mode="fit_with_cache",
        show_progress_bar=True,
    )
    model.fit(X, y)
    print(
        f"Fit completed in {time.perf_counter() - t0:.1f}s; moving KV-cache to CPU..."
    )

    model.show_progress_bar = False
    move_model_to_device(model, "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    print(f"Saved model to {args.out} ({args.out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
