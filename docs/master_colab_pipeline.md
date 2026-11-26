# AnimalCLEF 2026: Master Colab Pipeline

Documentation for [`notebooks/animalclef_master_colab.ipynb`](../notebooks/animalclef_master_colab.ipynb) — a self-contained, GPU-accelerated Google Colab pipeline (compatible with both **Colab Web** and the **VS Code Colab Extension**) for open-set individual animal re-identification across all four AnimalCLEF 2026 species.

---

## 1. Overview & Key Capabilities

- **Zero local repository dependencies:** Authenticates with Kaggle, downloads the competition dataset via `kagglehub`, constructs the canonical 3-way validation split, and runs end-to-end in a fresh Colab runtime.
- **Modular per-species sections:** Preprocessing constants, visual examples, segmentation/cropping, embedding extraction, validation tuning, and cluster diagnostics are self-contained inside each species section.
- **Pluggable solvers:** Each species exposes a swappable solver reference (`LYNX_SOLVER`, `SALAMANDER_SOLVER`, `TURTLE_SOLVER`, `LIZARD_SOLVER`) so clustering or re-ranking algorithms can be swapped without re-extracting embeddings.
- **Two-tier caching & Drive persistence:** Supports local runtime caching (`SAVE_CACHE_TO_DISK`) and optional Google Drive mirroring (`SAVE_TO_DRIVE`) for embeddings, SAM 2 segmentation masks, per-species predictions, and final submissions.

---

## 2. Prerequisites & Authentication

### Hardware & Environment
- **Runtime:** Google Colab with a CUDA GPU (T4 / L4 / A100). Inference automatically uses `torch.amp.autocast("cuda")` with `bfloat16` when supported or `float16` otherwise, falling back to CPU if CUDA is unavailable.
- **Dependencies (Cell `1.1`):** Quietly installs pinned packages including `transformers==4.47.1`, `timm`, `sam2`, `scikit-learn`, `scipy`, `opencv-python`, `matplotlib`, `python-dotenv`, `tqdm`, `wildlife-datasets`, `wildlife-tools`, and `LightGlue`.

### Kaggle Authentication (Cell `1.2`)
The notebook resolves `KAGGLE_API_TOKEN` in the following order:
1. **Google Drive `.env`:** Auto-mounts `/content/drive` if not already mounted and reads `KAGGLE_API_TOKEN` from `/content/drive/MyDrive/animalclef/.env`.
2. **Colab Secrets:** Reads `userdata.get("KAGGLE_API_TOKEN")`.
3. **Interactive Login:** Falls back to `kagglehub.login()`.

### Dataset Download (Cell `1.3`)
Downloads `animal-clef-2026` via `kagglehub.competition_download("animal-clef-2026")` into the local `kagglehub` cache and creates a relative symlink `data -> <kagglehub_path>`.

---

## 3. Pipeline Architecture

### Section 1: Setup, Validation Split & Vision Backbones
- **Validation Split (Cell `1.4`):** `create_or_load_val_split` builds a deterministic (`seed=42`) 3-way identity split for catalog species (`LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`):
  - **Train-only (~50% IDs):** Reference gallery only.
  - **Overlap (~25% IDs):** Images split 50/50 between gallery and query (evaluates **Lookup**).
  - **New (~25% IDs):** All images placed in query only (evaluates **Discovery**).
  - `TexasHornedLizards` has no training catalog (`0 / 0`) and runs in zero-shot **Discovery** mode.
- **Preloaded Models (Cell `1.5`):**
  - `conservationxlabs/miewid-msv3` (`512×512` input, ImageNet normalization) — used for Lynx, Salamander, and Horned Lizard.
  - `hf-hub:BVRA/MegaDescriptor-L-384` (`384×384` input, ImageNet normalization) — used for Sea Turtle.
  - `facebook/sam2-hiera-large` — used for Salamander and Horned Lizard segmentation.
- **Shared Extraction & Masking Helpers (Cell `1.5`):**
  - `downscale_max_side`: Caps the longer image side at `MAX_INPUT_SIDE = 1024` px using `Image.Resampling.LANCZOS` before preprocessing.
  - `get_or_compute_mask`: Loads cached 1-channel binary PNG masks (`{image_id}.png`) from local disk or Drive, or computes and caches them.
  - `extract_features_gpu`: Runs `batch_size = 64` GPU inference under `torch.inference_mode()` + `autocast`, with a 4-worker `ThreadPoolExecutor` for parallel image loading (and optional `parallel_preprocess=True` for stateless CPU preprocessors).
- **Shared Re-ID & Diagnostic Helpers (Cell `1.6`):**
  - `clean_and_smooth_mask`, `build_orientation_mask`, `compute_lookup_margins`, `predict_two_stage`, `save_species_predictions`, and `plot_final_cluster_stats` (prints cluster counts, plots cluster-size histogram, and renders a 2D cosine t-SNE scatter highlighting multi-image clusters vs. grey singletons).

### Sections 2–5: Per-Species Pipelines

| Section | Species | Preprocessing & Framing | Backbone | Solver Strategy |
|---|---|---|---|---|
| **2** | `LynxID2025` | Border-flood near-black removal (`LYNX_BLACK_THRESH = 10`, `LYNX_MIN_COMP_RATIO = 0.05`) + `1:1` square crop (`LYNX_MARGIN = 0.03`) | `MiewID-MSv3` | `solve_lynx_two_stage`: Orientation-masked 1-NN Lookup with Lowe's margin + Agglomerative Discovery |
| **3** | `SalamanderID2025` | HSV yellow-spot detection + 4 corner bg anchors prompting SAM 2 (`SAL_MIN_COMP_RATIO = 0.10`), mask cached as PNG, neutral grey `(128, 128, 128)` bg + `1:1` square padded by `SAL_MARGIN = 0.10` | `MiewID-MSv3` | `solve_salamander_viewpoint`: Per-viewpoint (`top`, `right`, `default`) Discovery thresholds + orientation-masked Lookup |
| **4** | `SeaTurtleID2022` | Uncropped original framing downscaled to max `1024 px` | `MegaDescriptor-L-384` | `solve_seaturtle_agglomerative`: Agglomerative Clustering (`average` / `complete` linkage sweep) |
| **5** | `TexasHornedLizards` | Cross-torso SAM 2 segmentation (5 fg + 6 bg anchors), mask cached as PNG, central ventral stomach ROI (`LIZARD_ROI_*`), neutral grey `(128, 128, 128)` `1:1` square | `MiewID-MSv3` | `solve_lizard_discovery`: Zero-shot Agglomerative Clustering (`LIZARD_DIST_TH = 0.29`, `linkage="average"`) |

### Section 6: Submission Assembly & Export (Cell `6.1`)
1. Collects test predictions from in-memory `best_test_predictions`, falling back to `runs/best_predictions/{dataset}.json` (local disk or Google Drive) if a species section was not run in the current session.
2. Remaps internal labels to canonical `cluster_{dataset}_{idx}` format and left-joins onto `data/sample_submission.csv`.
3. Enforces strict validation assertions: exact row count match, zero `NaN` values, and regex match `^cluster_[A-Za-z0-9]+_\d+$`.
4. Displays a styled `Submission Summary` table (`Images`, `Unique Clusters`, `Val ARI`, and `Total / Mean` row), writes `submissions/submission_master.csv`, optionally mirrors to Drive, and provides a clickable `FileLink` + Colab Web download.

---

## 4. Storage, Caching & Configuration Flags

Two boolean flags in **Cell `1.4`** control persistence:
- **`SAVE_CACHE_TO_DISK`** (default `True`): Controls writing intermediate artifacts (`val_split.json`, `.npz` embeddings, `.png` masks, and `.json` per-species predictions) to the local Colab runtime (`/content/`).
- **`SAVE_TO_DRIVE`** (default `True`): Controls mirroring artifacts and the final `submission_master.csv` to Google Drive (`/content/drive/MyDrive/animalclef/`).

> **Note on Reading from Drive:** `get_species_embeddings`, `get_or_compute_mask`, and Section `6.1` always check Google Drive as a read fallback whenever `/content/drive/MyDrive` is mounted, even if `SAVE_TO_DRIVE = False`.

### Artifact Locations

| Artifact | Local Path (`/content/...`) | Google Drive Path (`/content/drive/MyDrive/animalclef/...`) | Format |
|---|---|---|---|
| Competition data | `data/` (symlink to `kagglehub` cache) | — (not mirrored) | Raw dataset + `metadata.csv` |
| Validation split | `val_split.json` | — | JSON |
| Embeddings | `embeddings/{slug}/{crop_mode}/{split}_{model}_l2.npz` | `embeddings/{slug}/{crop_mode}/{split}_{model}_l2.npz` | Compressed NumPy archive |
| SAM 2 masks | `masks/{slug}/{image_id}.png` | `masks/{slug}/{image_id}.png` | 1-channel `uint8` PNG (`0` / `255`) |
| Per-species predictions | `runs/best_predictions/{dataset}.json` | `runs/best_predictions/{dataset}.json` | JSON (`{image_id: label}`) |
| Final submission | `submissions/submission_master.csv` | `submissions/submission_master.csv` | Kaggle submission CSV |

---

## 5. Operational Notes

- **Standalone Submission Assembly:** If `runs/best_predictions/{dataset}.json` exists for all 4 species (locally or on Drive), you can run only Cells `1.2`–`1.4`, `1.6`, and `6.1` to rebuild `submission_master.csv` without loading GPU models or running inference.
- **Invalidating Cache After Preprocessing Changes:** Embedding `.npz` files are keyed by `{slug}/{crop_mode}` rather than preprocessing constants. If you change `SAL_MARGIN`, `LYNX_MARGIN`, `MAX_INPUT_SIDE`, or ROI settings, delete the corresponding `embeddings/{slug}` folder (both locally and on Drive) so embeddings are recomputed.
- **Tuning Solvers Without Re-running SAM 2:** Once `embeddings/` (and optionally `masks/` for Salamander and Horned Lizard) are backed up to Google Drive, subsequent Colab sessions load embeddings in seconds and allow rapid iteration on thresholds, linkages, query expansion, or ensemble weights.
