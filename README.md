# VAE for synthetic multistate survival data

Generation of synthetic tabular data (binary features + survival times) with a Variational Autoencoder (VAE) in PyTorch, handling a multistate model defined by a transition matrix.

Two models are available:

- **standard**: the VAE works directly on the original table (one time column and one status column per event).
- **long**: patient trajectories are first converted to *long form* (one row per patient, with successive `Time_i` / `Arrival_state_i` steps), so the VAE learns the sequence of events. After generation, trajectories that are incompatible with the transition matrix are discarded.

## Structure

| File | Content |
|---|---|
| `common.py` | Configuration (columns, transition matrix, seed) and shared functions: data loading, conversion to and from long form, coherence check |
| `Encode_decode_STE.py` | Encoding/decoding of trajectories between normal format and long form |
| `VAE.py` | `VAE` model, `TabularVAEDataset`, loss, saving and loading |
| `train.py` | Training of the standard and/or long model |
| `generate.py` | Synthetic data generation from a trained model |

## Installation

```bash
pip install torch pandas numpy
```

## Input data

A CSV with a `Patient_ID` index containing:

- binary (0/1) columns for the features;
- for each event `X` of the transition matrix, a time column `X` and a status column `X_stat` (1 = event occurred, 0 = censored).

The events handled (see `STATES` and `TM` in `common.py`) are: `Diagnosed` → `CR` → `Relapse`, with the deaths `Death_without`, `Death_in_CR`, `Death_in_Relapse` as absorbing states.

The file must not contain missing values or negative values in the real-valued columns. Columns to exclude are set in `DROP_COLS` (`common.py`), non-binary real-valued ones in `REAL_COLS`.

> **Warning:** the data are clinical and must not be committed. Keep `Data/`, `models/` and `*.csv` in `.gitignore`.

## Usage

### 1. Training

```bash
python train.py --data Data/Real_Data/Cyto_Gen_Clinic_Survs.csv              # both models
python train.py --data Data/Real_Data/Cyto_Gen_Clinic_Survs.csv --mode long  # long form only
```

Main options:

| Option | Default | Description |
|---|---|---|
| `--mode` | `both` | `standard`, `long` or `both` |
| `--out` | `models` | output folder (one subfolder per model) |
| `--epochs` | 50000 | number of epochs |
| `--batch-size` | 64 | batch size |
| `--lr` | 1e-3 | learning rate |
| `--hidden-dim` | 128 | hidden layer size |
| `--latent-dim` | 16 | latent space size |

Each model saved in `models/<mode>/` contains `model.pth`, `model_info.txt`, `training_info.txt` and `preprocessing.json`.

### 2. Generation

```bash
python generate.py --model models/long --out Data/Synthetic_Data/synthetic_long.csv
python generate.py --model models/standard --out Data/Synthetic_Data/synthetic_standard.csv -n 5000 --sampling stochastic
```

| Option | Default | Description |
|---|---|---|
| `--model` | (required) | model folder; the mode is read from `preprocessing.json` |
| `--out` | (required) | output CSV |
| `-n` | n. of real patients | number of patients to generate |
| `--sampling` | `threshold` | `threshold` (0.5 cutoff / argmax) or `stochastic` (Bernoulli / multinomial) |

Besides the main CSV, `<out>_incoerenti.csv` is written with the patients discarded because their sequence of events violates the transition matrix.

## Notes

- The seed is fixed to `420` (`SEED` in `common.py`).
- Real-valued columns must be positive: the decoder uses a softplus output.
- When converting to long form, the code checks that encode + decode returns the original dataset.