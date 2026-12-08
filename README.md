# Replication kit: Testing ECG classifiers for input robustness using metamorphic testing

Code to reproduce the results of

> F. S. Butt, M. Méndez, M. F. Wagner, J. Schäfer, M. G. Merayo.
> *Testing ECG classifiers for input robustness using metamorphic testing.* Manuscript submitted to *Scientific Reports*.

The pipeline trains two Transformer classifiers for myocardial infarction (MI) detection on single ECG beats
(Model 01: raw signal; Model 02: chunk-wise wavelet transform), applies 22 metamorphic relations
(20 label-preserving, 2 control) to every test beat, logs every source/follow-up prediction, and computes the
statistics and tables reported in the paper.

## Contents

```
replication_kit/
├── README.md                    this file
├── requirements.txt             Python packages (tested versions)
├── mt_ecg_framework.py          complete pipeline as a script
├── data/                        put the two data files here (see "Data")

└── expected_results/            mr_summary.csv and head_to_head.csv of the run reported in the paper
```

The script and the notebook contain the same code; use whichever you prefer.

## Environment

Python 3.10 or newer. Install the packages with

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` lists the versions with which this kit was tested (Python 3.13, CPU). A GPU is used
automatically if PyTorch finds one; it is recommended for the full run but not required.

## Data

The experiments use the preprocessed single-beat version of the PTB Diagnostic ECG Database
(PhysioNet) created by Kachuee et al. (2018), *ECG heartbeat classification: a deep transferable
representation*: lead II, resampled to 125 Hz, one beat per row (187 samples, scaled to [0, 1] and
zero-padded at the end), followed by the label (0 = normal, 1 = MI).

1. Download the "ECG Heartbeat Categorization Dataset" from Kaggle:
   <https://www.kaggle.com/shayanfazeli/heartbeat>
2. Copy `ptbdb_normal.csv` and `ptbdb_abnormal.csv` into `data/`.

The two files together contain 14,552 beats (4,046 normal, 10,506 MI); the script prints these counts at
the start. A different folder can be used with the environment variable `MT_ECG_DATA_DIR`.

## 1. Quick check (a few minutes on a CPU)

Runs the whole pipeline with only 2 training epochs per model, to check that the installation works:

```
MT_ECG_QUICK=1 MPLBACKEND=Agg python mt_ecg_framework.py
```

The numbers from this run are **not** those of the paper.

## 2. Full run

```
MPLBACKEND=Agg python mt_ecg_framework.py
```

or open `mt_ecg_framework.ipynb` in Jupyter and run all cells. All outputs are written to `results_mt_ecg/`
(change with `MT_ECG_OUT_DIR`):

| Folder / file | Content |
|---|---|
| `models/` | trained weights (`<model>_seed42.pt`) and training histories |
| `instance_log.csv.gz` | one row per beat, relation, level and random draw (every source/follow-up pair) |
| `tables/mr_summary.csv` | per model, relation and level: LCR, violation rate with Clopper–Pearson CI, binomial P value, verdict |
| `tables/head_to_head.csv` | paired comparison of the two models (bootstrap CIs, P values, Holm-adjusted P values) |
| `tables/test_performance.csv` | performance on the unperturbed test set |
| `figures/` | figures, including `lcr_curves.png` |
| `settings.json` | all settings of the run |

Training uses early stopping on the validation accuracy (patience 50, at most 200 epochs for Model 01 and
500 for Model 02). If trained weights are found in `results_mt_ecg/models/`, they are loaded instead of
retraining.

### Reproducing the exact numbers of the paper

The data split is fixed (`SPLIT_SEED = 42`) and training uses seed 42. Retraining on different hardware
(CPU vs GPU, other library versions) can still give slightly different weights and therefore slightly
different numbers. To reproduce the reported numbers exactly, place the trained weights used in the paper
in `results_mt_ecg/models/` (`model01_raw_seed42.pt`, `model02_wavelet_seed42.pt`); the script then loads
them and skips training.

### Derived tables

After the full run:

```
python scripts/make_verdict_tables.py results_mt_ecg/tables/mr_summary.csv results_mt_ecg/tables
python scripts/make_table_s1.py       results_mt_ecg/tables/mr_summary.csv results_mt_ecg/tables/table_s1.tex
python scripts/check_claims.py        results_mt_ecg/tables
```

`check_claims.py` compares the outputs with the numbers stated in the text of the paper and prints PASS or
FAIL for each. Running it on `expected_results/` shows the reference outcome (all PASS).

## Where the results of the paper come from

| Paper | Source |
|---|---|
| Table 1 (metamorphic relations) | definitions in section 4 of the script/notebook |
| Table 2 (performance on the unperturbed test set) | `tables/test_performance.csv` |
| Table 3 (comparison of the two models) | `tables/head_to_head.csv` |
| Table 4 (verdicts per relation) | `scripts/make_verdict_tables.py` → `table4_verdicts.csv` |
| Fig. 4 (LCR per perturbation level) | `figures/lcr_curves.png` |
| Supplementary Table S1 (violation rates, Clopper–Pearson CIs, binomial P values) | `scripts/make_table_s1.py` |
| Supplementary Tables S2 and S3 (LCR per level) | column `LCR` of `tables/mr_summary.csv` |
| Supplementary Table S4 (results per category) | `scripts/make_verdict_tables.py` → `tableS4_categories.csv` |
| Failure analysis (confidence, beats failing several relations) | `tables/flip_rate_vs_confidence.csv`, `tables/per_ecg_failures_*.csv` and the printed output of section 9 |

Figs. 1 and 2 are drawings of the framework and the model architectures.

## Settings used in the paper

All settings are at the top of the script/notebook (section 0). The paper uses the defaults:
`TRANSFORM_DOMAIN = "raw"`, `N_REPEATS = 5` (all reported values use the first random draw),
`TAU1 = TAU2 = 0.05`, `CONFIDENT = 0.90`, `TRAIN_SEEDS = [42]`, `FIX_MODEL02_BATCH_FIRST = True`.

The code contains further analyses that are not reported in the paper and can be ignored or switched off:
decision-tree rules (section 9c), calibration of τ₁ across seeds (`CALIBRATE_TAU_FROM_SEEDS`), case studies
(section 12) and retraining with augmentation (`RUN_AUGMENTATION`, off by default).

## Changes compared with the code used for the paper

Only two changes, neither of which affects the results:

- the data folder and the output folder can be set with `MT_ECG_DATA_DIR` and `MT_ECG_OUT_DIR`
  (the original code used fixed paths on the authors' server);
- `MT_ECG_QUICK=1` enables the quick check above.

## Citation and contact

If you use this code, please cite the paper above. Questions: Fatima Sajid Butt, fatima.butt@fra-uas.de.
