# Local Baseline Experiments (`experiments/`)

This document covers the initial local Python experiment suite (`exp01`–`exp07_3`) that preceded the GPU-accelerated Master Colab Pipeline ([`notebooks/animalclef_master_colab.ipynb`](../notebooks/animalclef_master_colab.ipynb)). For a detailed technical narrative of these iterations, see [`docs/project_progress.md`](project_progress.md).

---

## 1. Validation Framework

The cached validation split (`val_split.json`) partitions training identities into 3 subsets to simulate open-set evaluation:
1. **Train-only (~50% identities)**: Kept in the reference gallery.
2. **Overlap (~25% identities)**: Images split 50/50 between gallery and query (**Lookup** simulation).
3. **New (~25% identities)**: All images sent to query only (**Discovery** simulation).

---

## 2. Local Validation Leaderboard

| Experiment | Method | ARI Lynx | ARI Salamander | ARI Turtle | **ARI Mean** | Submission | Test ARI |
|:---|:---|---:|---:|---:|---:|:---|:---|
| `exp01_baseline_dbscan` | DBSCAN starter (eps 0.3/0.2/0.4) | 0.0399 | 0.1120 | 0.8374 | **0.3298** | `submission_exp01.csv` | 0.19401 |
| `exp02_tuned_dbscan` | DBSCAN (tuned plateau eps) | 0.1910 | 0.1069 | 0.8184 | **0.3721** | `submission_exp02.csv` | — |
| `exp03_agglomerative` | Agglomerative (average linkage) | 0.2406 | 0.1175 | 0.8427 | **0.4003** | `submission_exp03.csv` | 0.25676 |
| `exp03_1_agglomerative` | Agglomerative fine-tuned (peak, `_l2`) | 0.2509 | 0.1250 | 0.8652 | **0.4137** | `submission_exp03_1.csv` | **0.31176** |
| `exp03_2_agglomerative` | Agglomerative peak (`cropped` Lynx/Sal `_l2`; orig Turtle/Lizard) | 0.2823 | 0.1246 | 0.8652 | **0.4241** | `submission_exp03_2.csv` | — |
| `exp03_3_agglomerative` | Agglomerative peak (`masked` Lynx/Sal `_l2`; orig Turtle/Lizard) | 0.2802 | 0.1141 | 0.8652 | **0.4199** | `submission_exp03_3.csv` | — |
| `exp04_hdbscan` | HDBSCAN (tuned per species) | 0.2020 | 0.1141 | **0.8705** | **0.3955** | `submission_exp04.csv` | — |
| `exp05_lookup_discovery` | Two-Phase (Lookup 1-NN + Discovery) | 0.2824 | 0.1209 | 0.8421 | **0.4152** | `submission_exp05.csv` | — |
| `exp06_margin_lookup` | Two-Phase (Lookup Margin + Discovery) | 0.2918 | 0.1240 | 0.8421 | **0.4193** | `submission_exp06.csv` | — |
| `exp07_orientation_aware` | Strict Orientation Lookup + Top/Right Discovery | 0.2871 | 0.1330 | 0.8425 | **0.4208** | `submission_exp07.csv` | 0.25974 |
| `exp07_1_orientation_aware` | Orientation Lookup + Peak Exp03.1 (`_l2`) | **0.3493** | 0.1340 | 0.8647 | **0.4494** | `submission_exp07_1.csv` | 0.29788 |
| `exp07_2_orientation_aware` | Orientation Lookup + Peak Exp03.2 (`cropped` Lynx/Sal `_l2`; orig Turtle/Lizard) | 0.3420 | **0.1347** | 0.8647 | **0.4471** | `submission_exp07_2.csv` | — |
| `exp07_3_orientation_aware` | Orientation Lookup + Peak Exp03.3 (`masked` Lynx/Sal `_l2`; orig Turtle/Lizard) | 0.3483 | 0.1066 | 0.8647 | **0.4399** | `submission_exp07_3.csv` | — |

---

## 3. Running Local Experiments

All experiments inherit from `BaseExperiment` (`experiments/base.py`) and output validated Kaggle CSVs (`cluster_{dataset}_{idx}`, 2,409 rows, 0 nulls) when run with `--submission`.

```powershell
# Setup environment (Python 3.10 via uv)
uv sync

# Exp 01–04: Clustering baselines
.venv\Scripts\python.exe -m experiments.exp01_baseline_dbscan
.venv\Scripts\python.exe -m experiments.exp02_tuned_dbscan
.venv\Scripts\python.exe -m experiments.exp03_agglomerative
.venv\Scripts\python.exe -m experiments.exp03_1_agglomerative --submission
.venv\Scripts\python.exe -m experiments.exp03_2_agglomerative --submission
.venv\Scripts\python.exe -m experiments.exp03_3_agglomerative --submission
.venv\Scripts\python.exe -m experiments.exp04_hdbscan

# Exp 05–07.3: Two-phase Lookup + Discovery & orientation-aware Re-ID
.venv\Scripts\python.exe -m experiments.exp05_lookup_discovery --submission
.venv\Scripts\python.exe -m experiments.exp06_margin_lookup --submission
.venv\Scripts\python.exe -m experiments.exp07_orientation_aware --submission
.venv\Scripts\python.exe -m experiments.exp07_1_orientation_aware --submission
.venv\Scripts\python.exe -m experiments.exp07_2_orientation_aware --submission
.venv\Scripts\python.exe -m experiments.exp07_3_orientation_aware --submission
```

### Fast Submission Generation & Validation

Use `--from-cache` to reuse tuned parameters from `runs/<exp_id>/config.json` without re-running sweeps, or validate any submission CSV directly:

```powershell
.venv\Scripts\python.exe -m experiments.exp07_2_orientation_aware --from-cache
.venv\Scripts\python.exe -m experiments.base submissions/submission_exp07_2.csv
```
