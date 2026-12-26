# Supplementary material

Reproducibility package for "Score or Structure? The Merge Architecture, Not the Base Learner, Decides Whether a Hybrid Survival Model Improves on Cox Regression".

## Data

**Stage3_anonymized-a9eaa59e.csv** - the MAASTRO stage III NSCLC cohort, 548 patients, 456 deaths, 24 variables. Published with Oberije C, De Ruysscher D, Houben R, et al. *A Validated Prediction Model for Overall Survival From Stage III Non-Small Cell Lung Cancer.* Int J Radiat Oncol Biol Phys. 2015;92(4):935-944. doi:10.1016/j.ijrobp.2015.02.048. Distributed by CancerData.org under CC BY-NC. See Stage3_dataset_README-dbe321d4.md for provenance, archive timestamps, hashes and the column dictionary.

Parsing note: semicolon separated, decimal comma, with a few cells using a decimal point. Read every column as string and replace "," with "." before converting to numeric. Missing values are empty cells.

METABRIC and GBSG2 are not redistributed here. METABRIC clinical data is at cBioPortal (`public/brca_metabric/data_clinical_patient.txt`); GBSG2 ships with scikit-survival as `load_gbsg2`.

## Scripts

| File | Produces |
|---|---|
| real_cohort-5ecc40c6.py | The full 15-model comparison on the MAASTRO cohort, 5x5 repeated stratified CV, seed 20261214 |
| real_cohort_figures-7993a512.py | Figures 6 and 7 (Kaplan-Meier by median risk, integrated Brier by model) |
| hybrid_v3-c8a1ef62.py | The 48-cell simulation grid and the METABRIC / GBSG2 runs for the base-learner and merge-architecture study |
| run_user_data-cc6dcd28.py | Runs the pipeline on an arbitrary cohort file |
| step2/ | The step-2 head-to-head comparison of classical and new constructions, plus its figure scripts |

Environment: Python 3.10, scikit-survival 0.25.0, scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, PyTorch for the Cox-loss MLP.

## Per-fold results

Every number in the paper comes from one of these files; no result is reported that is not a row here.

| File | Contents |
|---|---|
| real_cohort_per_fold-78f957e9.csv | MAASTRO, 25 folds x 15 models, Harrell C, Uno IPCW C, integrated Brier |
| v3_sim_per_fold-75d0e3b0.csv | Simulation, 240 folds x 7 models across 48 cells |
| v3_real_per_fold-34e0a906.csv | METABRIC and GBSG2, per fold |
| v3_extra_per_fold-c0672fdf.csv | Supplementary model runs for the simulation |

## Notes

- All preprocessing, imputation, spline bases, tree structures, risk scores and penalty choices are fitted inside the training fold only. Held-out folds are touched only by predict.
- Repeated cross-validation reuses patients across folds, so fold-level differences are descriptive and are not used for confirmatory inference. No p-values are reported.
- The MAASTRO cohort is a single-institution series. This is a model comparison, not external validation, and 548 patients with 456 events resolves differences of about 0.01 to 0.02 in the C-index, not smaller.
