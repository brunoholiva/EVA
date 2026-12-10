# EVA

EVA (Evolution of Viable Antibiotics) applies Covariance Matrix Adaptation - Evolution Strategy (CMA-ES) to optimize the antibiotic activity of generated molecules. It works by searching a chemical latent space (in this case, ChemBed-VAE), and scoring molecules using a predictive model (TabPFN-3.5 + MiniMol embeddings, see [brood](https://github.com/brunoholiva/brood) for more information on the oracle).

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv python pin 3.12

# NVIDIA GPU with CUDA 13.0 (default; enables GPU PyTorch + GPU MiniMol ONNX)
uv sync

# NVIDIA GPU with CUDA 12.x (GPU PyTorch + CPU MiniMol ONNX)
uv sync --no-group cu130 --group cu126
```

## Preparing the data

Place the training dataset at `data/predictor/predictor_training_data.csv`, then build the predictor, PCA model, and ChEMBL molecules starting pool:

```bash
uv run python scripts/train_tabpfn.py \
    --csv data/predictor/predictor_training_data.csv \
    --out data/predictor/tabpfn_minimol.joblib

uv run python scripts/fit_chembl_pca.py \
    --n-samples 100000 --variance 0.99 --out data/pca_chembl.joblib

uv run python scripts/build_chembl_init_pool.py \
    --n-samples 100000 --seed 12345 \
    --pca-path data/pca_chembl.joblib --out data/chembl_init_pool_100k.npy
```

## Usage

Run EVA with the default config ([`config.toml`](config.toml)):

```bash
uv run python EVA.py --config config.toml --seeds 1,2,3
```

Run the random baselines:

```bash
# Naive ChemBed sampling
uv run python EVA.py --config config.toml --solver naive --run-name naive_baseline --seeds 1,2,3

# Random ChEMBL screen
uv run python scripts/run_chembl_screen.py --seeds 1,2,3 --oracle-budget 100000
```

Run the REINVENT 4 benchmark (needs a separate install):

```bash
git clone --branch v4.9 --depth 1 https://github.com/MolecularAI/REINVENT4.git external/REINVENT4
uv sync --directory external/REINVENT4

uv run python benchmarks/reinvent/run_reinvent.py --mode no_df --seeds 1,2,3
uv run python benchmarks/reinvent/run_reinvent.py --mode with_df --seeds 1,2,3
```

See [`scripts/README.md`](scripts/README.md) for all data-prep, baseline, evaluation, and visualization scripts.


Outputs are written to `results/<run_name>/`:
- `candidates.csv` — unique hits (`P(active) >= hit_threshold`) ranked by score
- `curve.csv` — per-step progress
- `walkers.csv` — per-walker stats
- `summary.json` and `config.json` — final metrics (Novel `#Circles(0.75)` at `P >= 0.6` and `P >= 0.8`, unfiltered `#Circles(0.75)`) and resolved config

## Tests

```bash
uv run pytest -q
uv run ruff check .
```

## Methodology

EVA searches for diverse, novel antibiotic candidates using the `P(active)` objective:

![EVA algorithm overview](eva_algorithm.png)

