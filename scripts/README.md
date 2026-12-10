# EVA Scripts

Command-line utilities for data preparation, baseline screening, run evaluation, and `#Circles` visualization. Run all commands from the repository root via `uv run`.

## Data & Model Preparation

### `train_tabpfn.py`
Featurizes labeled training molecules into 512D MiniMol embeddings (on GPU by default) and fits the TabPFN v3.5 classifier with cached KV tensors (`models.predictor_path`).

```bash
uv run python scripts/train_tabpfn.py \
    --csv data/predictor/predictor_training_data.csv \
    --out data/predictor/tabpfn_minimol.joblib \
    --device cuda
```

### `fit_chembl_pca.py`
Encodes `100,000` standardized GuacaMol (ChEMBL 24) molecules (with strict 0% overlap against the oracle training CSV) through ChemBed's 256D VAE and fits a 100D whitened `PCA(n_components=0.99, whiten=True)` subspace.

```bash
uv run python scripts/fit_chembl_pca.py \
    --n-samples 100000 \
    --variance 0.99 \
    --out data/pca_chembl.joblib
```

### `build_chembl_init_pool.py`
Builds an unlabeled `(N, 100)` whitened-PCA initialization pool (`.npy`) plus a companion `*_meta.json` provenance and molecular-property report from non-overlapping GuacaMol ChEMBL molecules (`--n-samples 100000` for Config 51; `--n-samples 0` encodes the full `~1.26M` clean corpus).

```bash
uv run python scripts/build_chembl_init_pool.py \
    --n-samples 100000 \
    --seed 12345 \
    --pca-path data/pca_chembl.joblib \
    --out data/chembl_init_pool_100k.npy
```



## Evaluation & Visualization

### `evaluate.py`
Computes Novel & unfiltered `#Circles(0.75)` (at `P >= 0.6`, `P >= 0.8`, `15k`, and `50k`), QED, `cLogP`, Lipinski pass rate, PAINS/Brenk alert rates, training-set similarity, and CMA-ES dynamics across one or more run directories.

```bash
uv run python scripts/evaluate.py \
    results/51_pca_chembl_unwhitened_taboo_s1_ucb_cma_dd_minstd \
    results/reinvent_with_df
```

