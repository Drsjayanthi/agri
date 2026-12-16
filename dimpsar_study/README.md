# DIMPSAR leaf recognition study (fresh, self-contained)

This folder is independent of any earlier study folder. It writes all results to a new, empty root.

## Folder contents

| File | Role |
|---|---|
| `PREREGISTRATION.md` | Questions, protocol and analysis plan. Approve before freezing. |
| `config.py` | All settings. Paths come from `DIMPSAR_ROOT` and `DIMPSAR_DATA`. |
| `prepare_data.py` | Cleaning, near-duplicate groups, grouped, replicate and naive splits, audit. |
| `train.py` | One deep model, one seed, one split. Scores validation and test once each. |
| `predict_cross.py` | Scores the naive-split models on the grouped test images (inference only). |
| `baseline_handcrafted.py` | Classical baseline: hand-crafted features and logistic regression (CPU). |
| `threshold_sensitivity.py` | Near-duplicate grouping for each threshold setting (CPU, no training). |
| `evaluate.py`, `evaluate_extra.py` | All analyses. Retrain nothing. |
| `stats.py` | Metrics, temperature scaling, McNemar, Holm, bootstrap, paired twin effect. No torch. |
| `common.py` | Shared helpers and the frozen-file check. |
| `freeze.py` | Records SHA-256 hashes of the protocol and code, plus software versions. |
| `run_study.py` | Runs all stages in order, one log per stage. |
| `tests/` | Unit and end-to-end tests. None needs a GPU. |
| `dimpsar_study.ipynb` | Runner notebook: tests, freeze (guarded), run the study, show results. Calls the scripts; no separate logic. |
| `DEVIATIONS.md` | Log of any change after freezing. |

## Setup (Windows, Anaconda)

The study folder is `D:\LEAFSTUDY REVISED\dimpsar_study`. Quote the path, because it contains a space:

```bat
cd "D:\LEAFSTUDY REVISED\dimpsar_study"
conda create -n dimpsar python=3.11 -y
conda activate dimpsar
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip freeze > env_freeze.txt
```

Use the CUDA build that matches your driver. The command above is an example for CUDA 12.1.

## Run order

1. Set the folders for this session. The output folder must be new and empty:

```bat
set DIMPSAR_ROOT=D:\DIMPSAR_study_2026
set DIMPSAR_DATA=D:\Datasets\PLANTDATASET\dimpsar_leaf
```

2. Run the tests. They must all pass before anything else:

```bat
pytest -q tests
```

3. Review `PREREGISTRATION.md` section 9. The threshold checks run algorithmically as part of the study.

4. Approve `PREREGISTRATION.md`, then freeze:

```bat
python freeze.py
```

5. Run the study:

```bat
python run_study.py
```

Stages, in order: check, data, main, replicate, baseline, ablation, naive, cross, sensitivity, evaluate.
Each stage writes a log to `%DIMPSAR_ROOT%\outputs\logs\`.

If the study stops, fix the cause and run `python run_study.py --resume`. Finished runs are skipped.

## Outputs

- `outputs\splits.csv`, `classes.json`, `dataset_audit.json`, `removed_cross_class.csv`: data stage.
- `outputs\runs\<experiment>\<arch>_s<seed>\`: `best.pt`, `history.csv`, `val_probs.npz`, `test_probs.npz`, `run_config.json`.
- `outputs\runs\naive\<arch>_s<seed>\cross_grouped_test.npz`: naive models on the grouped test images.
- `outputs\runs\baseline\handcrafted_lr_s0\`: the classical baseline.
- `outputs\results\`: all tables. Key files:
  - `main_metrics_mean_sd.csv`, `architecture_pairs_summary.csv`: Q1
  - `replicate_split\`: Q1 replicate and ranking agreement
  - `leakage_paired_grouped_test.csv`, `leakage_paired_summary.json`: Q2, the main leakage result
  - `leakage_stratified_per_seed.csv`: Q2, observational
  - `threshold_sensitivity.csv`, `leakage_threshold_sensitivity.csv`: Q3 (groups and paired leakage at each threshold)
  - `baseline_vs_models.csv`, `baseline_summary.csv`: Q4
  - `calibration_mean_sd.csv`: Q6
  - `ablation_summary.csv`, `ablation_tests.csv`: ablations

## Rules

- Do not put results from an earlier study in `DIMPSAR_ROOT`. `run_study.py` refuses a non-empty output folder
  unless `--resume` is given.
- Do not edit a frozen file. `train.py`, `baseline_handcrafted.py` and `predict_cross.py` refuse to run if one has
  changed. Log the change in `DEVIATIONS.md`, then run `python freeze.py --refreeze`.
- Do not use `evaluate.py --allow-partial` for the final report. It is for interim looks only.
