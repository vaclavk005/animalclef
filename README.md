# AnimalCLEF 2026 Re-Identification

Repository for the [AnimalCLEF 2026](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav) challenge (open-set individual animal re-identification).

---

## 1. Problem Overview
AnimalCLEF 2026 combines **Lookup + Discovery** across 4 animal species:
- `LynxID2025` (*Lynx lynx*): Catalog available (Train + Test), *MiewID-MSv3* backbone.
- `SalamanderID2025` (*Salamandra salamandra*): Catalog available (Train + Test), *MegaDescriptor-L-384* backbone.
- `SeaTurtleID2022` (*Caretta caretta*): Catalog available (Train + Test), *MegaDescriptor-L-384* backbone.
- `TexasHornedLizards` (*Phrynosoma cornutum*): **Discovery only** (Test only), *MegaDescriptor-L-384* backbone.

Submissions are evaluated using the **Adjusted Rand Index (ARI)**.

---

## 2. Directory Layout

```text
animalclef/
├── data/
│   ├── metadata.csv                      # Full competition metadata
│   └── sample_submission.csv             # Kaggle submission template (2,409 rows)
├── docs/
│   ├── competition_overview.md           # Species, setup, format, and metric details
│   └── course_schedule.md                # Course milestones
├── embeddings/
│   ├── lynx/                             # Eurasian lynx (original & cropped miewid & megadescriptor)
│   ├── salamander/                       # Salamander (original & cropped megadescriptor)
│   ├── seaturtle/                        # Sea turtle (original & cropped megadescriptor)
│   └── horned_lizard/                    # Texas horned lizard (original test-only; no cropped)
├── experiments/
│   ├── validator.py                      # Validation split, ARI eval, JSONL logger
│   ├── exp01_baseline_dbscan.py          # Baseline DBSCAN (starter replication)
│   ├── exp02_tuned_dbscan.py             # DBSCAN with per-species plateau tuning
│   ├── exp03_agglomerative.py            # Agglomerative clustering (linkage='average')
│   └── make_submission.py                # Generates validated submissions/submission.csv
├── notebooks/
│   ├── extract_train_embeddings_colab.ipynb # Feature extraction & ZIP exporter pipeline
│   ├── test_agglomerative_analysis.ipynb    # Distance distributions, sweeps, 2D UMAP
│   └── visualize_umap_embeddings.ipynb      # Exploratory UMAP embeddings analysis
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

```powershell
# Exp 01: Baseline DBSCAN (starter notebook parameters)
.venv\Scripts\python.exe -m experiments.exp01_baseline_dbscan

# Exp 02: DBSCAN with per-species eps tuning & plateau selection
.venv\Scripts\python.exe -m experiments.exp02_tuned_dbscan

# Exp 03: Agglomerative Clustering (average linkage)
.venv\Scripts\python.exe -m experiments.exp03_agglomerative
```

### Local Validation Leaderboard

| Experiment | Method | ARI Lynx | ARI Salamander | ARI Turtle | **ARI Mean** |
|:---|:---|---:|---:|---:|---:|
| `exp01_baseline_dbscan` | DBSCAN starter (eps 0.3/0.2/0.4) | 0.0399 | 0.1120 | 0.8374 | **0.3298** |
| `exp02_tuned_dbscan` | DBSCAN (tuned plateau eps) | 0.1910 | 0.1069 | 0.8184 | **0.3721** |
| `exp03_agglomerative` | Agglomerative (average linkage) | **0.2406** | **0.1175** | **0.8427** | **0.4003** |

---

## 5. Generating Submissions

Generate a competition-ready submission into `submissions/submission.csv`:

```powershell
# Using best agglomerative experiment
.venv\Scripts\python.exe -m experiments.make_submission --exp-id exp03_agglomerative_average --output submissions/submission.csv

# Optional override for TexasHornedLizards threshold (default: 0.290)
.venv\Scripts\python.exe -m experiments.make_submission --exp-id exp03_agglomerative_average --lizard-param 0.29 --output submissions/submission.csv
```

### Kaggle Leaderboard Progress
- **Baseline starter**: `0.19401`
- **Agglomerative default**: `0.20307`
- **Agglomerative + tuned Lizard threshold (0.290)**: `0.25676` (+0.06275 over baseline)
