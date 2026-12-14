# ISA-OD

ISA-OD forecasts hourly rail origin–destination estimates from 24 hours of history. It uses a censored negative-binomial likelihood for counts suppressed below 40.

## Setup

Start in a fresh checkout with Python 3.11. The study used PyTorch 2.13 and a 16 GB NVIDIA GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The repository contains no study data or trained weights. Contact the corresponding author about authorised access to the processed DSpark data.

## Reproduce the main comparisons

Replace `/path/to` with the archive location. Extraction puts the three monthly tensors and station graphs in `data/processed/`. No raw files are needed.

```bash
python -m zipfile -e /path/to/ISA-OD_processed.zip .
bash scripts/reproduce.sh base
bash scripts/reproduce.sh baselines
bash scripts/reproduce.sh point-rules
```

- `base` trains ISA-OD on July 2019 and evaluates the fixed model in May and June 2020. July results include the historical mean.
- `baselines` trains DCRNN, AGCRN, ODformer, 2D-CNN and vector LSTM.
- `point-rules` uses the saved models to write the matched one-hour comparison in Table S10 to `outputs/point_rules.csv`.

For the loss comparison (Table 3) run `bash scripts/reproduce.sh losses` after `base`. For the exploratory retrospective comparison (Table 4) run `bash scripts/reproduce.sh shift` after `baselines`.

Metrics and checkpoints go to `outputs/`. ISA-OD uses seeds 1, 2, 3 and 42. Retraining can vary across hardware and software versions.
