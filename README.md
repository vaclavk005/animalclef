# AnimalCLEF 2026: Open-Set Animal Re-Identification

Repository for the [AnimalCLEF 2026](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav) challenge (MPV course project at ZČU FAV) — open-set individual animal re-identification combining **Lookup** (matching known catalog individuals) and **Discovery** (clustering unseen individuals), evaluated by **Adjusted Rand Index (ARI)**.

- **Final Kaggle Public Test ARI:** **`0.54352`** (**`+0.34951`** over the `0.19401` starter baseline)
- **Presentation Slides:** [`docs/animalclef_presentation.pdf`](docs/animalclef_presentation.pdf)
- **Master GPU Pipeline:** [`notebooks/animalclef_master_colab.ipynb`](notebooks/animalclef_master_colab.ipynb) ([pipeline docs](docs/master_colab_pipeline.md) | [submission log](docs/master_submissions.md))

---

## 1. Results Summary

### Final Per-Species Performance (`v8`)

| Species | Task Setup | Final Solver | Local Val ARI | Isolated Test ARI (`4×`) |
|:---|:---|:---|---:|---:|
| **`LynxID2025`** | Lookup + Discovery | `MiewID` + `vflip` TTA + `1.5× SuperPoint` boost + `k-reciprocal` re-ranking | 0.4379 | 0.3177 |
| **`SalamanderID2025`** | Lookup + Discovery | SAM 2 mask + `0.40 DISK + 0.60 SuperPoint` + 2-hop graph propagation | 0.4788 | 0.4204 |
| **`SeaTurtleID2022`** | Discovery | `0.45` sq-pad `MegaDescriptor` + `0.55` orig `MiewID` + `0.20× DISK` boost | 0.9124 | 0.6980 |
| **`TexasHornedLizards`** | Zero-Shot Discovery | SAM 2 ventral ROI + `0.65 MiewID + 0.35 SuperPoint` + elbow threshold | — | 0.7379 |
| **Mean / Total** | — | — | **0.6097** *(3 spp.)* | **0.54352** |

Full iteration history (`v1`–`v8`), ablations, and cluster statistics are logged in [`docs/master_submissions.md`](docs/master_submissions.md).

---

## 2. Pipeline & Methods

### Open-Set Validation Framework
To prevent leakage and tune thresholds reliably, training identities are partitioned deterministically (`seed=42`) into 3 subsets:
1. **Train-only (~50% IDs):** Reference gallery only.
2. **Overlap (~25% IDs):** Split 50/50 between gallery and query (evaluates **Lookup**).
3. **Unseen (~25% IDs):** Query only (evaluates **Discovery**).  
`TexasHornedLizards` has no training catalog (`0 / 0`) and is evaluated via unsupervised elbow selection and cluster inspection.

### Species-Specific Preprocessing
- **`LynxID2025`:** Border-connected black-background removal + tighter `1:1` square crop (`LYNX_MARGIN = 0.03`).
- **`SalamanderID2025`:** `SAM 2` (`sam2-hiera-large`) segmentation prompted by central yellow-spot anchors + `1:1` neutral grey `(128, 128, 128)` square padding.
- **`SeaTurtleID2022`:** Border-mean `1:1` square padding (for `MegaDescriptor-L-384`) paired with original framing (for `MiewID-MSv3`).
- **`TexasHornedLizards`:** `SAM 2` cross-torso segmentation + central ventral belly ROI + `1:1` neutral grey square padding.

### WildFusion & Species-Specific Solvers
1. **Global Candidate Shortlist:** `MiewID-MSv3` or `MegaDescriptor-L-384` L2 cosine similarity retrieves top-60 candidates (`top-20` for SeaTurtle).
2. **Local Keypoint Matching:** `SuperPoint` or `DISK` keypoints matched with `LightGlue` over foreground masks.
3. **Calibration & Boost:** Logistic regression (Platt scaling) calibrates match counts into probabilities (`max(0, p - 0.5)` positive boost).
4. **Species-Specific Post-Processing & Clustering:**
   - **Lynx:** `95%` original + `5%` vertical-flip `MiewID` TTA + `1.5× SuperPoint` boost + `k-reciprocal` re-ranking (`k1=10, k2=3, λ=0.80`) → Lookup + Discovery (`average` linkage).
   - **Salamander:** `0.40 DISK + 0.60 SuperPoint` ensemble (MiewID used only for top-60 shortlist) + thresholded 2-hop graph propagation (`prop_th=0.75`) → viewpoint-aware Lookup + Discovery.
   - **SeaTurtle:** Cross-mode L2 blend (`0.45` sq-pad `MegaDescriptor` + `0.55` orig `MiewID`) + `0.20× DISK` boost → Agglomerative clustering (`average` linkage).
   - **Horned Lizard:** `0.65 MiewID + 0.35 log1p(SuperPoint)` → Agglomerative clustering (`average` linkage) with unsupervised elbow threshold (`th=0.39`).

---

## 3. Repository Structure

```text
animalclef/
├── notebooks/
│   ├── animalclef_master_colab.ipynb   # Main end-to-end GPU Colab pipeline
│   └── ...                              # Preprocessing, WildFusion & analysis notebooks
├── docs/
│   ├── animalclef_presentation.pdf      # Final course presentation slides
│   ├── master_colab_pipeline.md         # Master pipeline architecture & caching
│   ├── master_submissions.md            # Iteration log (v1–v8) & Kaggle LB scores
│   ├── local_experiments.md             # Initial local script experiments (exp01–exp07_3)
│   └── ...                              # Competition overview, schedule, progress, papers
├── experiments/                         # Initial local clustering scripts
├── scripts/                             # Embedding L2 normalization helper
├── data/                                # Competition metadata & sample submission
└── pyproject.toml                       # Local Python 3.10 dependencies (uv)
```

---

## 4. Setup & Reproducibility

### Master Colab Pipeline (Recommended)
[`notebooks/animalclef_master_colab.ipynb`](notebooks/animalclef_master_colab.ipynb) runs end-to-end on a Colab GPU (T4/L4/A100) with zero local dependencies:
- Installs dependencies (`transformers==4.47.1`, `timm`, `sam2`, `LightGlue`, `wildlife-datasets`, `wildlife-tools`).
- Authenticates via Google Drive `.env`, Colab Secrets (`KAGGLE_API_TOKEN`), or interactive login, and downloads `animal-clef-2026` via `kagglehub`.
- Caches embeddings, SAM 2 PNG masks, `LightGlue` pair matches, and per-species predictions locally and optionally on Google Drive.
- Assembles and format-validates `submissions/submission_master.csv` (`2,409` rows, `cluster_{dataset}_{idx}`).

### Local Environment & Initial Experiments
The initial local clustering scripts (`exp01`–`exp07_3`) use [`uv`](https://docs.astral.sh/uv/) with Python 3.10:

```powershell
uv sync
```

See [`docs/local_experiments.md`](docs/local_experiments.md) and [`docs/project_progress.md`](docs/project_progress.md) for commands, validation tables, and results of the local script baselines.
