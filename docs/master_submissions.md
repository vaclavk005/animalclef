# AnimalCLEF 2026: Master Colab Submissions Log

Submission tracking for [`notebooks/animalclef_master_colab.ipynb`](../notebooks/animalclef_master_colab.ipynb), recording Kaggle Test ARI, local validation ARI, cluster counts, and what changed in each iteration.

---

## Leaderboard Overview

| Run | Date | Kaggle Test ARI | Mean Val ARI (3 spp.) | Lynx Val ARI | Salamander Val ARI | Turtle Val ARI | Total Test Clusters | Summary of Changes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 (Baseline Master)** | 2026-11-27 | **0.28345** | **0.4902** | 0.3536 | 0.2531 | 0.8638 | 1,027 | Initial end-to-end master Colab baseline (`MAX_INPUT_SIDE=1024`, `MiewID-MSv3` for Lynx/Sal/Lizard, `MegaDescriptor-L-384` for Turtle) |
| **v2 (Lizard WildFusion + Lynx Updates)** | 2026-11-28 | **0.35403** | — | ~0.354–0.360 | 0.2531 | 0.8638 | — | Added `solve_lizard_wildfusion` (`MiewID` + `DISK`/`LightGlue`, target `205–220` clusters); updated Lynx (`LYNX_USE_ORIENTATION_MASK=False`, widened grids, `solve_lynx_wildfusion` Platt calibration) |
| **v3 (Salamander WildFusion Ensemble)** | 2026-11-29 | **0.41796** | — | ~0.354–0.360 | **0.4467** | 0.8638 | — | Salamander WildFusion progression: `DISK` (`0.41278` Kaggle / `0.4104` Val) → `SuperPoint` (`0.4248` Val) → `solve_salamander_wildfusion_ensemble` (`0.40 DISK + 0.60 SuperPoint`, `0.4467` Val / `0.41796` Kaggle) + `SeaTurtle` two-stage/square-pad & detailed cluster stats |
| **v4 (Lynx WildFusion Boost)** | 2026-12-01 | **0.44057** | — | **0.3869** | **0.4467** | 0.8638 | — | `solve_lynx_wildfusion_boost`: `MiewID-MSv3` + `vflip` TTA (`0.05`), `use_bridge_mask=False`, positive-only `LightGlue` boost (`SuperPoint`, `lg_weight=1.5`, `tau=0.63`, `delta=0.01`, `disc_th=0.63`, `average` linkage, `shortlist_k=60`) |
| **v5 (Lynx K-Reciprocal Re-Ranking)** | 2026-12-03 | **0.45761** | — | **0.4379** | **0.4467** | 0.8638 | — | `solve_lynx_rerank`: Zhong et al. `k-reciprocal` re-ranking over unified `(Gallery + Query)` boosted matrix (`SuperPoint`, `lg_weight=1.5`, `k1=10`, `k2=3`, `lambda=0.80`, `tau=0.47`, `delta=0.01`, `disc_th=0.80`, `average` linkage) |
| **v6 (SeaTurtle WildFusion Boost)** | 2026-12-05 | **0.48218** | **0.5990** | **0.4379** | **0.4467** | **0.9124** | — | `solve_seaturtle_wildfusion_boost`: cross-mode L2 ensemble (`0.45` `square` `MegaDescriptor-L-384` + `0.55` `original` `MiewID-MSv3`) + positive-only `DISK` `LightGlue` boost (`lg_weight=0.20`, `shortlist_k=20`, `th=0.66`, `average` linkage; `170` test clusters) |
| **v7 (Lizard SuperPoint + Elbow)** | 2026-12-05 | **0.53128** | **0.5990** | **0.4379** | **0.4467** | **0.9124** | — | `solve_lizard_wildfusion` switched from `DISK` to `SuperPoint` (`lg_weight=0.35`, `shortlist_k=60`, `10,572` cached pairs) + removed `(205, 220)` target-count tuning in favor of unsupervised elbow threshold selection (`th=0.39`, `average` linkage; `216` test clusters) |
| **v8 (Salamander 2-Hop Graph Prop)** | 2026-12-05 | **0.54352** | **0.6097** | **0.4379** | **0.4788** | **0.9124** | — | `solve_salamander_graph_prop`: thresholded 2-hop graph propagation (`prop_th=0.75`, `damp=1.0`) over unified `(Gallery + Query)` `0.40 DISK + 0.60 SuperPoint` matrix with separate `top-60` Gallery/Query shortlists (`0.4788` Val ARI; `0.10509` isolated Salamander Kaggle / `4×=0.4204`) |

### Per-Species Kaggle Test Breakdown (Latest — v8)

Isolated per-species Kaggle submissions (`submissions/species/*.csv`, target species clusters vs. single cluster for the remaining 3 species):

| Species | Kaggle (1/4) | Isolated Test ARI (`4×`) | Local Val ARI |
|---|---:|---:|---:|
| **TexasHornedLizards** | `0.18448` | **0.7379** | — |
| **SeaTurtleID2022** | `0.17451` | **0.6980** | `0.9124` |
| **SalamanderID2025** | **`0.10509`** | **0.4204** | **`0.4788`** |
| **LynxID2025** | `0.07943` | **0.3177** | `0.4379` |
| **Total / Mean** | **`0.54352`** | mean **`0.5435`** | **`0.6097`** *(3 spp.)* |

---

## Detailed Run Notes

### v8 — Salamander 2-Hop Graph Propagation (`0.54352` Kaggle Test ARI)
- **Date:** 2026-12-05
- **Score Delta:** **`+0.01224`** vs. v7 (`0.53128` → **`0.54352`**), **`+0.26007`** vs. v1 (`0.28345` → **`0.54352`**)
- **Configuration & Changes:**
  - **`SalamanderID2025` (`solve_salamander_graph_prop`):**
    - Built a unified `(Gallery + Query)` orientation-masked similarity matrix using `0.40 DISK + 0.60 SuperPoint` (`w_miew=0.0`) with separate `top-60 Gallery` and `top-60 Query` `MiewID` shortlists per image (bidirectional shortlist coverage lifted the unpropagated base from `0.4467` to `0.4547` Val ARI).
    - Applied thresholded 2-hop graph propagation (`_propagate_2hop_thresholded`: `sim_prop = max(sim_all, damp * max_k (A[i, k] * A[k, j]))` for edges `>= prop_th`), keeping degree-`0` true singletons untouched while bridging `{g_A -- q_1 -- q_2}` chains.
    - Selected **`prop_th=0.75, damp=1.0`** (`tau=0.78`, `delta=0.0`, `disc_ths={'top': 0.30, 'right': 0.275, 'default': 0.35}`, `linkage="average"`), lifting **Val ARI** from `0.4467` → **`0.4788`** (`+0.0321`) and **isolated Salamander Kaggle Test ARI** from `0.09285` (`4×=0.3714`) → **`0.10509`** (`4×=0.4204`).
    - **Test Cluster Stats (`689` images):** `599` total clusters (`547/599 = 91.3%` singletons, `52` multi-image clusters holding `142/689 = 20.6%` images, `max_size=6`): `215/689` (`31.2%`) Known Lookup → `212` IDs (`+10` vs. v3) and `474/689` (`68.8%`) Discovery → `387` clusters (`337/387 = 87.1%` singletons, `-10` vs. v3).
  - **Rejected Salamander Alternatives Tested in Session:**
    - `solve_salamander_wildfusion_boost` (hard-neg Platt + positive boost): `0.4292` Val ARI (`1.0 * cal_m` inflated false-positive similarities, collapsing `'top'` discovery threshold to `0.02`).
    - `solve_salamander_rerank` (`k-reciprocal` re-ranking): `0.4307` Val ARI (fixed `k1`/`k2` neighborhood polluted 1–2 image Salamander identities).
    - `solve_salamander_lgbm` (CPU `LightGBM` pair-scorer): `0.2933` Val ARI (`639 pos` vs `35,734 hard-neg` 1:56 imbalance and overfitting).

### v7 — Lizard SuperPoint WildFusion & Unsupervised Elbow (`0.53128` Kaggle Test ARI)
- **Date:** 2026-12-05
- **Score Delta:** **`+0.04910`** vs. v6 (`0.48218` → **`0.53128`**), **`+0.24783`** vs. v1 (`0.28345` → **`0.53128`**)
- **Configuration & Changes:**
  - **`TexasHornedLizards` (`solve_lizard_wildfusion`, Discovery-only over `274` test images):**
    - Switched local keypoint extractor from `DISK` (`v2`–`v6`) to **`SuperPoint`** (`LIZARD_LOCAL_FEATURE = "superpoint"`, `max_kps=512`, `512x512` inner oval `0.44` + eroded non-grey foreground mask, `10,572` cached `LightGlue` pairs over `shortlist_k=60`).
    - Kept WildFusion similarity blend (`0.65 * MiewID-MSv3 + 0.35 * log1p(SuperPoint + LightGlue)`, `ms0 > 0.5`) and `AgglomerativeClustering(linkage="average")`.
    - Removed hardcoded `LIZARD_TARGET_CLUSTERS = (205, 220)` selection and replaced it with **unsupervised elbow threshold selection** (`LIZARD_WF_DIST_TH = None`, max perpendicular distance to normalized chord on `LIZARD_WF_THRESH_GRID = np.linspace(0.15, 0.55, 41)`), plus side-by-side elbow plot (`5.3`) and Top-10 multicluster visual inspection (`5.3.1`).
    - Selected **`th = 0.39`** (`216` test clusters: `168` singletons, `48` multi-image, `max_size=6`), lifting isolated Lizard Kaggle contribution from `0.13537` (`0.5415` Test ARI) to **`0.18448`** (**`0.7379` Test ARI**, **`+0.1964`**) and overall **Kaggle Test ARI** to **`0.53128`**.
- **Observations & Next Hypotheses:**
  - `SuperPoint` outperforms `DISK` substantially on ventral horned-lizard scale/spot patterns (`+0.1964` species Test ARI), and the unsupervised elbow naturally landed at `216` clusters without target-count tuning.
  - `LynxID2025`, `SalamanderID2025`, and `SeaTurtleID2022` unchanged from `v6`.

### v6 — SeaTurtle WildFusion Boost (`0.48218` Kaggle Test ARI)
- **Date:** 2026-12-05
- **Score Delta:** **`+0.02457`** vs. v5 (`0.45761` → **`0.48218`**), **`+0.19873`** vs. v1 (`0.28345` → **`0.48218`**)
- **Configuration & Changes:**
  - **`SeaTurtleID2022` (progression from `v1`/`v5` baseline `0.8638` Val ARI / `0.14994` isolated Kaggle contribution):**
    1. **Border-mean `1:1` square pad (`preprocess_seaturtle_square`):** Lifted `MegaDescriptor-L-384` Val ARI from `0.8641` (`original`) to `0.8703` (`square`).
    2. **Cross-mode L2 ensemble (`solve_seaturtle_ensemble`, `square` `MegaDescriptor-L-384` + `original` `MiewID-MSv3`):** Selected cross-mode framing (`0.9125` peak Val ARI vs. `0.9114` for `original+original` and `0.9068` for `square+square`). Selecting `w_mega=0.45, w_miew=0.55, th=0.66, linkage="average"` reached **`0.9101` Val ARI** (`178` test clusters, `65` singletons = `36.5%`, `max=11`) and **`0.17064`** isolated Kaggle contribution (`+0.02070` over baseline).
       - *Rejected variants:* `w_mega=0.25, linkage="complete", th=0.77` reached `0.9125` Val ARI but over-merged test into `99` clusters (`0.14151` Kaggle); `solve_seaturtle_two_stage_ensemble` (`w_mega=0.40`, `0.9042` Val ARI) scored `0.15662` Kaggle.
    3. **Positive-only `DISK + LightGlue` boost (`solve_seaturtle_wildfusion_boost`, `AgglomerativeClustering`):** Built on top of the selected cross-mode ensemble (`w_mega=0.45`, `square` `MegaDescriptor` + `original` `MiewID`). Platt-calibrated `DISK` (`max_kps=256`, `512x512`, `original`) `LightGlue` match counts on `val_gallery` (`<=500` positive vs. `<=500` hard-negative pairs) over `shortlist_k=20` (`55,066` cached pairs), adding `lg_weight * max(0, cal_l - 0.5)` with `lg_weight=0.20, th=0.66, linkage="average"`. Lifted **Val ARI** to **`0.9124`**, producing **`170` test clusters** (`54` singletons = `31.8%`, `116` multi-image holding `446/500 = 89.2%`, `median=2.0`, `mean=2.94`, `max=11`) and **`0.17451`** isolated Kaggle contribution (`0.69804` SeaTurtle Test ARI, **`+0.02457`** over `0.14994`), lifting overall **Kaggle Test ARI** to **`0.48218`**.
- **Observations & Next Hypotheses:**
  - `average` linkage generalizes much better to the 500-image `SeaTurtleID2022` test split than `complete` linkage despite nearly identical Val ARI (`0.9124` vs. `0.9125`).
  - Next target: `TexasHornedLizards` (`superpoint` / `DISK + SuperPoint` WildFusion ensemble with unsupervised elbow threshold selection).

### v5 — Lynx K-Reciprocal Re-Ranking (`0.45761` Kaggle Test ARI)
- **Date:** 2026-12-03
- **Score Delta:** **`+0.01704`** vs. v4 (`0.44057` → **`0.45761`**), **`+0.17416`** vs. v1 (`0.28345` → **`0.45761`**)
- **Configuration & Changes:**
  - **`LynxID2025` (`solve_lynx_rerank`):**
    - Built the unified `(Gallery + Query)` positive-boosted similarity matrix (`MiewID-MSv3` + `vflip` TTA `0.05` + `1:1` Platt-calibrated `LightGlue` boost over `shortlist_k=60`) and applied Zhong et al. `k-reciprocal` re-ranking (`k1_k2_grid=((6,2), (10,3), (15,4), (20,6))`, `lambda_grid=(0.2, 0.4, 0.6, 0.8)`).
    - **`DISK` (`lg_weight=1.0`, `362,604` cached pairs):** reached **`0.4052` Val ARI** (`k1=15, k2=4, lambda=0.80, tau=0.47, delta=0.0, disc_th=0.83`).
    - **`SuperPoint` (`lg_weight=1.5`, `292,022` cached pairs):** reached **`0.4379` Val ARI** (`k1=10, k2=3, lambda=0.80, tau=0.47, delta=0.01, disc_th=0.80, linkage="average"`), lifting **Kaggle Test ARI** to **`0.45761`**.
- **Observations & Next Hypotheses:**
  - Smaller `k1` (`10`) with `lambda=0.80` works best for `LynxID2025` because many individuals only have a few images per flank, so larger `k1` (`20`) pulls in unrelated neighbors.
  - Note: `+0.0510` Val ARI on Lynx translates to `+0.01704` on overall Kaggle Test ARI because `LynxID2025` is 1 of 4 evaluated species.
  - Next candidates: `α-QE` / `MegaDescriptor-L-384` blend or soft `left–right` orientation prior before re-ranking, or applying small-`k1` `k-reciprocal` re-ranking to `TexasHornedLizards` / per-orientation `SalamanderID2025`.

### v4 — Lynx WildFusion Positive-Boost (`0.44057` Kaggle Test ARI)
- **Date:** 2026-12-01
- **Score Delta:** **`+0.02261`** vs. v3 (`0.41796` → **`0.44057`**), **`+0.15712`** vs. v1 (`0.28345` → **`0.44057`**)
- **Configuration & Changes:**
  - **`LynxID2025` (`solve_lynx_wildfusion_boost`):**
    - Disabled cross-orientation blocking (`use_bridge_mask=False`; blocking `left` vs. `right` degraded Val ARI by `-0.064`).
    - Added `vflip` TTA (`tta_weight=0.05`, baseline `lg_w=0.00` Val ARI `0.3641`) and positive-only Platt-calibrated `LightGlue` boost (`cal_m + lg_weight * max(0, cal_l - 0.5)`).
    - Evaluated single local extractors independently over `shortlist_k=60` (`k=512`, `erode=2`): `DISK` (`313,366` cached pairs, best Val ARI `0.3858` at `lg_weight=1.0`) vs. `SuperPoint` (`234,265` cached pairs, best Val ARI **`0.3869`** at `lg_weight=1.5`); naive `disk+sp` averaging (`0.3777`) was dropped.
    - Selected **`SuperPoint`** (`lg_weight=1.5`, `tau=0.63`, `delta=0.01`, `disc_th=0.63`, `linkage="average"`), lifting Lynx **Val ARI** to **`0.3869`** and **Kaggle Test ARI** to **`0.44057`**.
- **Observations & Next Hypotheses:**
  1. **Calibration & weights note:** Further tuning of the `platt_lg` hard-negative ratio, `boost_offset`, and `lg_weight` can improve Val ARI (e.g., `DISK` at `1:3` ratio, `boost_offset=0.30`, `lg_weight=3.50` reached `0.3931` Val ARI, whereas `1:5`/`1:10` with `0.50` offset suppressed all boosts); kept the simpler `1:1` / `0.50` baseline in code rather than over-tuning coupled hyperparameters.
  2. **Step 2:** Apply `K-Reciprocal Re-Ranking` (Zhong et al.) over the boosted similarity matrix.
  3. **Step 3:** Unified `Gallery + Query` graph clustering with Leiden (`CPMVertexPartition`, dual-threshold `core_th` / `expand_th` with `min_shared >= 2`).
  4. **Step 4:** Pairwise `LightGBM` classifier (`GroupKFold` by identity) + unified Leiden graph.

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
