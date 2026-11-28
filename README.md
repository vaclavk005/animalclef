# AnimalCLEF 2026 Re-Identification

Repository for the [AnimalCLEF 2026](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav) challenge (open-set individual animal re-identification).

---

## 1. Problem Overview
AnimalCLEF 2026 combines **Lookup + Discovery** across 4 animal species:
- `LynxID2025` (*Lynx lynx*): Catalog available (Train + Test), *MiewID-MSv3* backbone.
- `SalamanderID2025` (*Salamandra salamandra*): Catalog available (Train + Test), *MegaDescriptor-L-384* backbone.
- `SeaTurtleID2022` (*Caretta caretta*): Catalog available (Train + Test), *MegaDescriptor-L-384* backbone.
- `TexasHornedLizards` (*Phrynosoma cornutum*): **Discovery only** (Test only), *MiewID-MSv3* backbone (with optional *MegaDescriptor-L-384*).

Submissions are evaluated using the **Adjusted Rand Index (ARI)**.

---

## 2. Directory Layout

```text
animalclef/
├── data/
│   ├── metadata.csv                      # Full competition metadata
│   ├── sample_submission.csv             # Kaggle submission template (2,409 rows)
│   ├── images/                           # Original Kaggle images
│   ├── cropped/                          # Exported tight / ROI crops (natural BG)
│   └── masked/                           # Exported neutral grey (128,128,128) cutouts
├── docs/
│   ├── competition_overview.md           # Species, setup, format, and metric details
│   ├── course_schedule.md                # Course milestones
│   ├── master_colab_pipeline.md          # Master all-in-one Colab pipeline documentation
│   ├── master_submissions.md             # Master Colab submission log & Kaggle LB scores
│   └── project_progress.md               # Detailed experiment progression & findings
├── embeddings/
│   ├── lynx/                             # Eurasian lynx (original, cropped & masked miewid & megadescriptor)
│   ├── salamander/                       # Salamander (original, cropped & masked megadescriptor)
│   ├── seaturtle/                        # Sea turtle (original megadescriptor)
│   └── horned_lizard/                    # Texas horned lizard (original, cropped & masked miewid & megadescriptor)
├── experiments/
│   ├── base.py                           # BaseExperiment ABC, formatting & validation
│   ├── validator.py                      # Validation split, ARI eval, JSONL logger
│   ├── exp01_baseline_dbscan.py          # Baseline DBSCAN (starter replication)
│   ├── exp02_tuned_dbscan.py             # DBSCAN with per-species plateau tuning
│   ├── exp03_agglomerative.py            # Agglomerative clustering (linkage='average')
│   ├── exp03_1_agglomerative.py          # Agglomerative fine-tuning (peak thresholds, _l2)
│   ├── exp03_2_agglomerative.py          # Agglomerative fine-tuning (cropped _l2; orig turtle & lizard)
│   ├── exp03_3_agglomerative.py          # Agglomerative fine-tuning (masked _l2; orig turtle & lizard)
│   ├── exp04_hdbscan.py                  # HDBSCAN with per-species tuning
│   ├── exp05_lookup_discovery.py         # Two-phase Lookup + Discovery
│   ├── exp06_margin_lookup.py            # Margin-aware Lookup + Discovery
│   ├── exp07_orientation_aware.py        # Orientation-constrained Re-ID
│   ├── exp07_1_orientation_aware.py      # Orientation-aware Re-ID (peak Exp03.1, _l2)
│   ├── exp07_2_orientation_aware.py      # Orientation-aware Re-ID (cropped _l2; orig turtle & lizard)
│   └── exp07_3_orientation_aware.py      # Orientation-aware Re-ID (masked _l2; orig turtle & lizard)
├── scripts/
│   └── normalize_embeddings.py           # Precompute unit L2 embeddings (*_l2.npz)
├── notebooks/
│   ├── animalclef_master_colab.ipynb     # Master all-in-one Colab pipeline (preprocessing, GPU extraction, solvers, export)
│   ├── lynx_cropping_colab.ipynb         # Lynx border-flood cropping & grey masking pipeline
│   ├── sam2_salamanders_colab.ipynb      # SAM 2 salamander segmentation (yellow spot anchors)
│   ├── sam2_horned_lizards_colab.ipynb   # SAM 2 horned lizard segmentation & ventral ROI
│   ├── extract_train_embeddings_colab.ipynb # Legacy feature extraction & ZIP exporter
│   ├── test_agglomerative_analysis.ipynb # Distance distributions, sweeps, 2D UMAP (per-species mode)
│   └── visualize_umap_embeddings.ipynb   # Exploratory UMAP embeddings analysis
├── runs/                                 # Per-run artifacts (predictions, curves, config)
├── submissions/                          # Output submissions ready for Kaggle
├── experiments_summary.jsonl             # Central experiment leaderboard
├── val_split.json                        # Cached 3-way split (Lookup + Discovery)
├── pyproject.toml                        # Project dependencies
└── README.md
```

---

## 3. Setup

This project uses [`uv`](https://docs.astral.sh/uv/) with Python 3.10.

```powershell
uv sync
```

---

## 4. Validation Framework

The validation split (`val_split.json`) partitions training identities into 3 subsets to faithfully simulate the open-set evaluation:
1. **Train-only (~50% identities)**: Kept in reference gallery.
2. **Overlap (~25% identities)**: Images split 50/50 between gallery and query (**Lookup** simulation).
3. **New (~25% identities)**: All images sent to query only (**Discovery** simulation).

### Running Experiments

Each experiment can be executed directly. Passing `--submission` will validate, tune parameters, and automatically generate a verified Kaggle submission CSV matching `cluster_{dataset}_{int_id}`:

```powershell
# Exp 01: Baseline DBSCAN (starter notebook parameters)
.venv\Scripts\python.exe -m experiments.exp01_baseline_dbscan

# Exp 02: DBSCAN with per-species eps tuning & plateau selection
.venv\Scripts\python.exe -m experiments.exp02_tuned_dbscan

# Exp 03: Agglomerative Clustering (average linkage)
.venv\Scripts\python.exe -m experiments.exp03_agglomerative

# Exp 03.1: Agglomerative Clustering (fine-tuned peak thresholds, pre-normalized _l2)
.venv\Scripts\python.exe -m experiments.exp03_1_agglomerative --submission

# Exp 03.2: Agglomerative Clustering (cropped Lynx/Sal _l2; original Turtle & Lizard @ 0.29)
.venv\Scripts\python.exe -m experiments.exp03_2_agglomerative --submission

# Exp 03.3: Agglomerative Clustering (masked Lynx/Sal _l2; original Turtle & Lizard @ 0.29)
.venv\Scripts\python.exe -m experiments.exp03_3_agglomerative --submission

# Exp 04: HDBSCAN with per-species tuning
.venv\Scripts\python.exe -m experiments.exp04_hdbscan

# Exp 05: Two-Phase Pipeline (Lookup + Discovery)
.venv\Scripts\python.exe -m experiments.exp05_lookup_discovery --submission

# Exp 06: Margin-Aware Two-Phase Pipeline (Lookup with Lowe's Margin + Discovery)
.venv\Scripts\python.exe -m experiments.exp06_margin_lookup --submission

# Exp 07: Orientation-Aware Re-ID (Strict Orientation Lookup + Split Salamander Discovery)
.venv\Scripts\python.exe -m experiments.exp07_orientation_aware --submission

# Exp 07.1: Orientation-Aware Re-ID (Peak Exp03.1 Discovery + L2 Embeddings)
.venv\Scripts\python.exe -m experiments.exp07_1_orientation_aware --submission

# Exp 07.2: Orientation-Aware Re-ID (cropped Lynx/Sal _l2; original Turtle & Lizard @ 0.29)
.venv\Scripts\python.exe -m experiments.exp07_2_orientation_aware --submission

# Exp 07.3: Orientation-Aware Re-ID (masked Lynx/Sal _l2; original Turtle & Lizard @ 0.29)
.venv\Scripts\python.exe -m experiments.exp07_3_orientation_aware --submission
```

### Local Validation Leaderboard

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

## 5. Generating and Validating Submissions

All experiments are self-contained and inherit from `BaseExperiment`. Submissions enforce canonical competition formatting (`cluster_{dataset}_{idx}`), 2,409 rows, and 0 missing values.

### Generating Submission with Full Validation
Runs validation, tunes parameters, logs artifacts, and outputs verified submission:
```powershell
.venv\Scripts\python.exe -m experiments.exp07_2_orientation_aware --submission
```

### Fast Generation from Cached Parameters
Uses tuned parameters from `runs/<exp_id>/config.json` without re-running validation sweeps:
```powershell
.venv\Scripts\python.exe -m experiments.exp07_2_orientation_aware --from-cache
.venv\Scripts\python.exe -m experiments.exp07_3_orientation_aware --from-cache
.venv\Scripts\python.exe -m experiments.exp03_2_agglomerative --from-cache
.venv\Scripts\python.exe -m experiments.exp03_3_agglomerative --from-cache
.venv\Scripts\python.exe -m experiments.exp07_1_orientation_aware --from-cache
.venv\Scripts\python.exe -m experiments.exp03_1_agglomerative --from-cache
```

### Validating Any Submission CSV
Validate any submission file against competition requirements (regex format, 2,409 rows, 0 nulls):
```powershell
.venv\Scripts\python.exe -m experiments.base submissions/submission_exp07_2.csv
```

### Kaggle Leaderboard Progress
- **Exp 01 (`exp01_baseline_dbscan`)**: `0.19401` (DBSCAN starter baseline replication)
- **Exp 03 (`exp03_agglomerative`)**: `0.25676` (Agglomerative average linkage, tuned Lizard threshold 0.290)
- **Exp 07 (`exp07_orientation_aware`)**: `0.25974` (Orientation-constrained two-phase pipeline)
- **Exp 07.1 (`exp07_1_orientation_aware`)**: `0.29788` (Orientation-aware with L2 embeddings & Exp 03.1 peak discovery)
- **Exp 03.1 (`exp03_1_agglomerative`)**: `0.31176` (L2-normalized embeddings, peak threshold fine-tuning, +0.11775 over baseline)

