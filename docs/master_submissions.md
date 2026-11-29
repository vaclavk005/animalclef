# AnimalCLEF 2026: Master Colab Submissions Log

Submission tracking for [`notebooks/animalclef_master_colab.ipynb`](../notebooks/animalclef_master_colab.ipynb), recording Kaggle Test ARI, local validation ARI, cluster counts, and what changed in each iteration.

---

## Leaderboard Overview

| Run | Date | Kaggle Test ARI | Mean Val ARI (3 spp.) | Lynx Val ARI | Salamander Val ARI | Turtle Val ARI | Total Test Clusters | Summary of Changes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 (Baseline Master)** | 2026-11-27 | **0.28345** | **0.4902** | 0.3536 | 0.2531 | 0.8638 | 1,027 | Initial end-to-end master Colab baseline (`MAX_INPUT_SIDE=1024`, `MiewID-MSv3` for Lynx/Sal/Lizard, `MegaDescriptor-L-384` for Turtle) |
| **v2 (Lizard WildFusion + Lynx Updates)** | 2026-11-28 | **0.35403** | — | ~0.354–0.360 | 0.2531 | 0.8638 | — | Added `solve_lizard_wildfusion` (`MiewID` + `DISK`/`LightGlue`, target `205–220` clusters); updated Lynx (`LYNX_USE_ORIENTATION_MASK=False`, widened grids, `solve_lynx_wildfusion` Platt calibration) |
| **v3 (Salamander WildFusion Ensemble)** | 2026-11-29 | **0.41796** | — | ~0.354–0.360 | **0.4467** | 0.8638 | — | Salamander WildFusion progression: `DISK` (`0.41278` Kaggle / `0.4104` Val) → `SuperPoint` (`0.4248` Val) → `solve_salamander_wildfusion_ensemble` (`0.40 DISK + 0.60 SuperPoint`, `0.4467` Val / `0.41796` Kaggle) + `SeaTurtle` two-stage/square-pad & detailed cluster stats |

---

## Detailed Run Notes

### v3 — Salamander WildFusion & DISK+SuperPoint Ensemble (`0.41796` Kaggle Test ARI)
- **Date:** 2026-11-29
- **Score Delta:** **`+0.06393`** vs. v2 (`0.35403` → **`0.41796`**), **`+0.13451`** vs. v1 (`0.28345` → **`0.41796`**)
- **Configuration & Changes:**
  - **`SalamanderID2025` (primary driver of improvement — 3-step progression):**
    1. **`DISK + LightGlue` (`solve_salamander_wildfusion`):** Fused `MiewID-MSv3` global cosine similarity (`0.40`) with Platt-calibrated `DISK` + `LightGlue` (`ms0 > 0.5`, top-60 orientation-masked shortlist, `512x512` SAM 2 non-grey mask, `max_kps=512`, `131,766` cached pairs). Lifted **Val ARI** from `0.2531` → `0.4026` (`lg_weight=0.5`, `578` test clusters, `502/578` = `86.9%` singletons) → **`0.4104`** (`lg_weight=0.6`, `tau=0.77`, `delta=0.03`, `disc_ths={'top': 0.3, 'right': 0.275, 'default': 0.35}`, `linkage="average"`), reaching **`0.41278` Kaggle Test ARI** (`+0.05875` vs. v2).
    2. **`SuperPoint + LightGlue` (`solve_salamander_wildfusion`, `SAL_LOCAL_FEATURE="superpoint"`):** Swapping to `SuperPoint` lifted **Val ARI** further to **`0.4248`** (`lg_weight=0.7`, `tau=0.77`, `delta=0.0`, `disc_ths={'top': 0.275, 'right': 0.30, 'default': 0.35}`, `linkage="average"`, `597` test clusters, `188/689` = `27.3%` known lookup).
    3. **`MiewID + DISK + SuperPoint` Ensemble (`solve_salamander_wildfusion_ensemble`):** Independently Platt-calibrated `DISK` and `SuperPoint` `LightGlue` scores over the `MiewID` top-60 shortlist (reusing both `131,766`-pair caches), sweeping `SAL_WF_ENS_TOTAL_WEIGHTS` (`0.4–1.0`) and `SAL_WF_ENS_SP_SHARES` (`0.0–1.0`). Selected **`w_miew=0.0, w_disk=0.4, w_sp=0.6`** (`tau=0.78`, `delta=0.0`, `disc_ths={'top': 0.30, 'right': 0.25, 'default': 0.35}`, `linkage="average"`), lifting **Val ARI** to **`0.4467`** and **Kaggle Test ARI** to **`0.41796`** (`602` test clusters: `205/689` (`29.8%`) known lookup → `203` IDs; `484/689` (`70.2%`) discovery → `399` clusters, `87.0%` singletons, `max_size=6`).
  - **`SeaTurtleID2022`:** Added `preprocess_seaturtle_square` (border-mean `1:1` square pad) + `TURTLE_CROP_MODE` switch (`"original"` / `"square"`), `solve_seaturtle_two_stage`, and refined `0.01`-step threshold grids.
  - **Preprocessing & Diagnostics:** Standardized `SuperPoint` + `DISK` extraction and `2x4` comparison plots for `LynxID2025`, `SalamanderID2025`, and `TexasHornedLizards`; enhanced `plot_final_cluster_stats` with separate Known Lookup vs. Discovery breakdowns.
- **Observations & Next Hypotheses:**
  - `MiewID` acts best as the top-60 shortlist filter (`w_miew=0.0` at blend time), while combining both local matchers (`0.40 DISK + 0.60 SuperPoint`) improves both Known Lookup coverage (`27.3%` → `29.8%`) and Val/Test ARI (`0.41278` → **`0.41796`**).
  - Next high-leverage experiments:
    1. Test `TURTLE_CROP_MODE = "square"` and `solve_seaturtle_two_stage` on `SeaTurtleID2022`.
    2. Test `solve_lynx_ensemble` (`MiewID-MSv3 + MegaDescriptor-L-384`) or lower `ms0` threshold in `solve_lynx_wildfusion` on `LynxID2025`.
    3. Test `LIZARD_LOCAL_FEATURE = "superpoint"` and `DISK + SuperPoint` ensemble on `TexasHornedLizards`.

### v2 — Lizard WildFusion + Lynx Updates (`0.35403` Kaggle Test ARI)
- **Date:** 2026-11-28
- **Score Delta:** **`+0.07058`** vs. v1 (`0.28345` → **`0.35403`**)
- **Configuration & Changes:**
  - **`TexasHornedLizards` (primary driver of improvement):** Switched to `solve_lizard_wildfusion` — `MiewID-MSv3` global cosine similarity (`0.65`) fused with `log1p`-normalized `DISK` + `LightGlue` (`ms0 > 0.5`, top-60 MiewID shortlist, `512x512` inner oval + non-grey foreground mask, `max_kps=512`), clustered via `AgglomerativeClustering(linkage="average")` targeting **`205–220`** clusters (near test count `217`).
  - **`LynxID2025` (secondary/uncertain contribution):** Disabled mandatory orientation masking (`LYNX_USE_ORIENTATION_MASK = False`, raising `solve_lynx_two_stage` Val ARI from `0.3536` to `0.3542`), widened search grids (`LYNX_DISC_TH_GRID`, `LYNX_TAU_GRID`, `LYNX_MARGIN_GRID`), added `solve_lynx_two_stage_tta` (vertical-flip TTA, degraded to `0.2769` at `w=0.5`), and refined `solve_lynx_wildfusion` (switched from skewed `IsotonicRegression` to unbiased Platt scaling on `LightGlue` + clipped `MiewID` cosine similarity + `lg_weight` sweep, reaching `0.3548–0.3702` Val ARI depending on grid step, with `lg_weight=0.0` at `0.3601` on the `0.01`-step grid). Exact isolated contribution of Lynx vs. Lizard in this submission was not ablated separately.
  - **`SalamanderID2025` & `SeaTurtleID2022`:** Unchanged (`0.2531` and `0.8638` Val ARI).
- **Observations & Next Hypotheses:**
  - `DISK + LightGlue` over the ventral stomach ROI (`solve_lizard_wildfusion`) appears to be the main reason for the jump to **`0.35403`**, as local belly spot/scale geometry matches well across horned lizard images.
  - On `LynxID2025`, `DISK + LightGlue` with `ms0 > 0.5` did not consistently outperform pure `MiewID-MSv3` (`0.3601` Val ARI). Next experiments to isolate/improve further:
    1. Run `solve_lynx_ensemble` (`MiewID-MSv3 + MegaDescriptor-L-384`) with the `0.01`-step grids.
    2. Optionally ablate `LIZARD_LOCAL_FEATURE = "superpoint"` vs. `"disk"` and `LIZARD_WF_WEIGHT` on `TexasHornedLizards`.
    3. Isolate whether Lynx `solve_lynx_two_stage` vs. `solve_lynx_wildfusion` improves Kaggle Test ARI independently.

### v1 — Baseline Master (`0.28345` Kaggle Test ARI)
- **Date:** 2026-11-27
- **Output file:** `submissions/submission_master.csv` (`2,409` rows, `1,027` total clusters)
- **Configuration:**
  - **Shared preprocessing:** `MAX_INPUT_SIDE = 1024` (Lanczos), `batch_size = 64`, `autocast` mixed precision.
  - **`LynxID2025`:** Border-flood square crop (`LYNX_MARGIN = 0.03`), `MiewID-MSv3`, `solve_lynx_two_stage` → **Val ARI `0.3536`** (`tau=0.6067`, `delta=0.0`, `disc_th=0.66`, `linkage="average"`), **52** test clusters (11 singletons, 41 multi-image).
  - **`SalamanderID2025`:** SAM 2 (`sam2-hiera-large`) yellow-spot segmentation + `1:1` grey square (`SAL_MARGIN = 0.10` padded on canvas), `MiewID-MSv3`, `solve_salamander_viewpoint` → **Val ARI `0.2531`** (`tau=0.7367`, `delta=0.02`, `disc_ths={'top': 0.20, 'right': 0.35, 'default': 0.35}`, `linkage="complete"`), **560** test clusters (464 singletons, 96 multi-image).
  - **`SeaTurtleID2022`:** Uncropped `1024 px` capped images, `MegaDescriptor-L-384`, `solve_seaturtle_agglomerative` → **Val ARI `0.8638`** (`distance_threshold=0.625`, `linkage="average"`), **212** test clusters (89 singletons, 123 multi-image).
  - **`TexasHornedLizards`:** SAM 2 cross-torso segmentation + central ventral stomach ROI + `1:1` grey square, `MiewID-MSv3`, `solve_lizard_discovery` (`distance_threshold=0.29`, `linkage="average"`) → **203** test clusters (171 singletons, 32 multi-image).
- **Observations & Next Hypotheses:**
  - `SalamanderID2025` local Val ARI jumped from `0.1347` (`exp07_2`) to **`0.2531`**, confirming the benefit of `MiewID-MSv3` + `1:1` grey square framing with clean canvas margin.
  - Despite the higher Mean Val ARI (`0.4902` vs `0.4494` in `exp07_1`), Kaggle Test ARI (`0.28345`) is lower than `exp03_1` (`0.31176`) and `exp07_1` (`0.29788`). Likely suspects to test independently next:
    1. `TexasHornedLizards` using SAM 2 stomach ROI at `0.29` (171 singletons out of 274 images) vs. `original` framing.
    2. `SalamanderID2025` `560` clusters out of `689` test images (`464` singletons — potentially over-fragmented by `complete` linkage / `top: 0.20`).
    3. `LynxID2025` `delta=0.0` (no ambiguity margin) and `tau=0.6067`.
