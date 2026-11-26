# AnimalCLEF 2026: Project Progress & Experimentation Report

**Course:** MPV (Metody počítačového vidění), Faculty of Applied Sciences (FAV), University of West Bohemia (ZČU)  
**Author:** Václav Kučera  
**Task:** Individual Animal Re-Identification (Lookup + Discovery)  
**Metric:** Adjusted Rand Index (ARI)  

---

## 1. Executive Summary & Progression

I developed an iterative open-set animal re-identification framework addressing both **Lookup** (matching to known catalog individuals) and **Discovery** (clustering novel individuals). The system progressed from a naive DBSCAN starter baseline (**0.3298 mean ARI**) to an orientation-aware two-phase pipeline (**0.4494 mean ARI** on uncropped L2 embeddings; **0.4471** with `1:1` square-cropped Lynx and SAM 2 cropped Salamander), achieving a **+36.3% relative improvement**.

### Experiments Summary Table

| ID | Method / Architecture | Features | Key Parameters / Strategy | Lynx | Salamander | Turtle | Mean ARI | $\Delta$ vs Base |
|---|---|---|---|---|---|---|---|---|
| **`exp01`** | DBSCAN Baseline | MegaDescriptor-L / MiewID | Default starter `eps`, $min\_samples=2$ | 0.0399 | 0.1120 | 0.8374 | **0.3298** | — |
| **`exp02`** | Tuned DBSCAN | MegaDescriptor-L / MiewID | Per-species `eps` sweep, smoothed plateau | 0.1910 | 0.1069 | 0.8184 | **0.3721** | +0.0423 |
| **`exp03`** | Agglomerative Clustering | MegaDescriptor-L / MiewID | Linkage `average`, smoothed plateau | 0.2406 | 0.1175 | 0.8427 | **0.4003** | +0.0705 |
| **`exp04`** | HDBSCAN | MegaDescriptor-L / MiewID | Tuned $min\_cluster\_size$, `cluster_selection_epsilon` | 0.2020 | 0.1141 | **0.8705** | **0.3955** | +0.0657 |
| **`exp05`** | Two-Phase (Lookup + Discovery) | MegaDescriptor-L / MiewID | 1-NN cosine lookup ($\tau_{lookup}$) + `exp03` discovery | 0.2824 | 0.1209 | 0.8421 | **0.4152** | +0.0854 |
| **`exp06`** | Margin-Aware Two-Phase | MegaDescriptor-L / MiewID | Lowe's margin ($s_1 - s_2 \ge \delta$) + `exp03` discovery | 0.2918 | 0.1240 | 0.8421 | **0.4193** | +0.0895 |
| **`exp07`** | Orientation-Aware Two-Phase | MegaDescriptor-L / MiewID | Mask cross-orientation matches + orientation split discovery | 0.2871 | 0.1330 | 0.8425 | **0.4208** | +0.0910 |
| **`exp03_1`** | Agglomerative Fine-Tuned | MegaDescriptor-L / MiewID (`_l2`) | Peak threshold + linkage sweep (`average`/`complete`) | 0.2509 | 0.1250 | 0.8652 | **0.4137** | +0.0839 |
| **`exp07_1`** | **Orientation-Aware Two-Phase (Peak)** | **MegaDescriptor-L / MiewID (`_l2`)** | **Margin lookup + `exp03_1` peak discovery thresholds** | **0.3493** | 0.1340 | 0.8647 | **0.4494** | **+0.1196** |
| **`exp03_2`** | Agglomerative (`cropped` `_l2`) | Cropped Lynx/Sal (`_l2`); orig Turtle/Lizard | Peak threshold sweep (`Lizard=0.29`) | 0.2823 | 0.1246 | 0.8652 | **0.4241** | +0.0943 |
| **`exp03_3`** | Agglomerative (`masked` `_l2`) | Masked Lynx/Sal (`_l2`); orig Turtle/Lizard | Peak sweep on `(128,128,128)` cutouts (`Lizard=0.29`) | 0.2802 | 0.1141 | 0.8652 | **0.4199** | +0.0901 |
| **`exp07_2`** | Orientation-Aware (`cropped` `_l2`) | Cropped Lynx/Sal (`_l2`); orig Turtle/Lizard | Orientation lookup + `exp03_2` peak (`Lizard=0.29`) | 0.3420 | **0.1347** | 0.8647 | **0.4471** | +0.1173 |
| **`exp07_3`** | Orientation-Aware (`masked` `_l2`) | Masked Lynx/Sal (`_l2`); orig Turtle/Lizard | Orientation lookup + `exp03_3` peak (`Lizard=0.29`) | 0.3483 | 0.1066 | 0.8647 | **0.4399** | +0.1101 |

---

## 2. Validation Framework

To ensure local validation reliably reflects test-set open-set conditions, I constructed a realistic **3-way split**:
* **`train_only` (~50% identities):** Present only in the reference gallery (catalog).
* **`overlap` (~25% identities):** Split across gallery and query sets (evaluates **Lookup**).
* **`new` (~25% identities):** Present only in query set (evaluates **Discovery**).

Evaluation is performed per species on the query set using the true multi-class Adjusted Rand Index.

---

## 3. Phase-by-Phase Technical Evolution

### Phase 1: Overcoming Chaining & Algorithm Benchmarking (`exp01` – `exp04`)
* **Problem in Baseline (`exp01`):** Default DBSCAN ($min\_samples=2$) suffered from severe "chaining" (percolation), grouping distinct identities into single giant clusters and yielding near-zero scores on Lynx (`0.0399`).
* **Grid Sweep & Plateau Heuristic (`exp02`):** Per-species `eps` tuning improved ARI to `0.3721`. I introduced a **smoothed plateau heuristic** (window smoothing + lower 25th percentile of $\ge 95\%$ peak) as a safeguard against catastrophic under-clustering on unseen test splits (interactive demo in [`notebooks/plateau_threshold_selection_demo.ipynb`](../notebooks/plateau_threshold_selection_demo.ipynb)).
* **Agglomerative Clustering (`exp03`):** Replacing DBSCAN with Agglomerative Clustering (`linkage='average'`) eliminated chaining effects, raising ARI to `0.4003`.
* **HDBSCAN Exploration (`exp04`):** Demonstrated competitive performance on turtles (`0.8705`), but lower overall (`0.3955`) due to excessive noise unclustering on Lynx.

### Phase 2: Decoupled Two-Phase Architecture (`exp05` – `exp07`)
Single-step clustering conflates matching known individuals with discovering new ones. I decoupled the pipeline into:
1. **Lookup Phase:** Match query instances against the known gallery catalog.
2. **Discovery Phase:** Cluster remaining unmatched query instances using Agglomerative Clustering.

* **1-NN Lookup (`exp05`):** Swept species-specific cosine similarity thresholds $\tau_{lookup}$. Lynx precision reached $70.4\%$ with matched queries assigned to known catalog IDs, pushing mean ARI to `0.4152`.
* **Lowe's Margin Test (`exp06`):** Required both minimum similarity ($s_1 \ge \tau$) and a confidence gap over the second-best match ($s_1 - s_2 \ge \delta$). This filtered ambiguous matches, boosting Lynx lookup precision from $70.4\%$ to $84.9\%$ and ARI to `0.4193`.
* **Orientation Awareness (`exp07`):** Salamander and Lynx flank patterns vary heavily between left, right, and dorsal views. By masking cross-orientation matches during Lookup and splitting discovery clustering by viewpoint, Salamander ARI jumped from `0.1175` to `0.1330` (mean ARI `0.4208`).

### Phase 3: Threshold Calibration & Peak Discovery (`exp03_1`, `exp07_1`)
* **Revisiting the Plateau Heuristic (`exp03_1`):** 
  * The conservative plateau heuristic (lower 25th percentile) was originally designed to prevent DBSCAN chaining.
  * In Agglomerative Clustering, average and complete linkages naturally prevent chaining. The plateau was artificially over-fragmenting clusters (e.g., pulling turtle threshold down from `0.64` to `0.38`).
  * Switching to the **peak threshold** and optimizing linkage per species (`average` for Lynx/Turtle, `complete` for Salamander) raised standalone clustering ARI to `0.4137`.
* **State-of-the-Art Pipeline (`exp07_1`):**
  * Integrated pre-normalized $L_2$ embeddings, margin-filtered orientation-aware lookup, and `exp03_1` peak discovery thresholds.
  * Lynx ARI climbed to **`0.3493`** and SeaTurtle to **`0.8647`**, establishing the uncropped peak score of **`0.4494 mean ARI`**.

### Phase 4: Image Preprocessing — Border Cropping, SAM 2 Segmentation & Grey Masking (`exp03_2`, `exp03_3`, `exp07_2`, `exp07_3`)
* **Eurasian Lynx ([`notebooks/lynx_cropping_colab.ipynb`](../notebooks/lynx_cropping_colab.ipynb)):** Border-connected black-background masking (`BLACK_THRESHOLD=10`, 4-connectivity flood from edges preserving dark interior fur/eyes) + symmetric `1:1` square cropping (`OUTPUT_MARGIN=0.03`, preserving the original `1:1` aspect ratio before `512×512` MiewID resizing) and neutral grey `(128, 128, 128)` replacement (`masked`). Keeping square crops improved standalone Agglomerative Lynx ARI from `0.2509` (`exp03_1`) to `0.2823` (`exp03_2`, holding peak threshold steady at `0.640` with `27` test clusters vs `22` in `exp03_1`) and `0.2802` (`exp03_3`), while two-phase Lookup + Discovery reached `0.3420` (`exp07_2`, `83.0%` lookup acc) and `0.3483` (`exp07_3`, `83.0%` lookup acc).
* **Fire Salamander ([`notebooks/sam2_salamanders_colab.ipynb`](../notebooks/sam2_salamanders_colab.ipynb)):** Automated SAM 2 (Hiera-Large) segmentation prompted by top-3 central circular yellow spot distance-transform peaks (`circularity >= 0.20`) and 4 corner negative anchors. Natural tight crops achieved the highest Salamander ARI (`0.1347` in `exp07_2` vs `0.1340` in `exp07_1`), while synthetic grey cutout edges degraded Salamander matching (`0.1141` in `exp03_3`, `0.1066` in `exp07_3`, with `22.0%` lookup precision and `tau` clipped at the `0.760` lower grid boundary).
* **Texas Horned Lizard ([`notebooks/sam2_horned_lizards_colab.ipynb`](../notebooks/sam2_horned_lizards_colab.ipynb)):** Initial SAM 2 cropping (`cropped`/`masked` `miewid_l2`) enlarged ventral scale patterns and shifted test cosine similarities upward, causing false merges between distinct lizards at `t=0.29` and hurting prior Kaggle test LB scores. All four runs (`exp03_2`, `exp03_3`, `exp07_2`, `exp07_3`) therefore keep `TexasHornedLizards` on **`original` `miewid_l2` at threshold `0.290`** (`219` test clusters).
* **Summary of Local Validation Impact:** `1:1` square cropping + SAM 2 cropped Salamanders boosted standalone clustering (`exp03_2`: `0.4241` vs `exp03_1`'s `0.4137`), while in Two-Phase Re-ID `exp07_2` (`0.4471`) achieved the best Salamander ARI (`0.1347`) right behind uncropped `exp07_1` (`0.4494`) and ahead of `masked` `exp07_3` (`0.4399`).

### Phase 5: Unified GPU Colab Pipeline ([`notebooks/animalclef_master_colab.ipynb`](../notebooks/animalclef_master_colab.ipynb))
* **Shift from Individual Scripts to Colab:** Subsequent development transitioned from standalone local experiment scripts (`exp01`–`exp07_3`) to a single self-contained Google Colab notebook due to the GPU compute required for `SAM 2 Hiera-Large` segmentation, `MiewID-MSv3` / `MegaDescriptor-L-384` embedding extraction, and planned local feature extraction.
* **Independent Per-Species Tuning:** Each species lives in an isolated section with swappable solvers (`LYNX_SOLVER`, `SALAMANDER_SOLVER`, `TURTLE_SOLVER`, `LIZARD_SOLVER`), allowing independent tuning and diagnostics (validation curves, cluster size histograms, 2D t-SNE projections) without re-running other species.
* **Persistent Caching & Standalone Assembly:** Extracted embeddings, Salamander/Lizard SAM 2 PNG masks, and per-species predictions are cached locally and optionally mirrored to Google Drive, while Section 6 assembles and validates `submissions/submission_master.csv` from memory or cached JSONs (see [`docs/master_colab_pipeline.md`](master_colab_pipeline.md)).

---

## 4. Key Findings for Course Presentation

1. **Clustering Algorithm Choice:** Agglomerative clustering with `average` or `complete` linkage vastly outperforms DBSCAN by eliminating transitive chaining without discarding points as noise.
2. **Threshold Selection Strategy:** Conservative plateau heuristics are vital for density-based methods (DBSCAN), but peak selection on smoothed curves is optimal for hierarchical linkage clustering (visualized in [`notebooks/plateau_threshold_selection_demo.ipynb`](../notebooks/plateau_threshold_selection_demo.ipynb)).
3. **Decoupled Architecture:** The Two-Phase (Lookup + Discovery) framework with Lowe's ambiguity margin is strictly superior to monolithic clustering for open-set animal re-ID.
4. **Viewpoint Constraints:** Enforcing orientation compatibility prevents false-positive catalog associations across distinct camera perspectives.
5. **Species-Dependent Preprocessing Impact:** Keeping `1:1` square aspect ratio avoids geometric distortion and improves standalone Lynx Agglomerative ARI (`0.2823` vs `0.2509`), natural tight crops yield the best Salamander ARI (`0.1347` `cropped` vs `0.1066` `masked`), and zero-shot test species like `TexasHornedLizards` require `original` framing at `0.29` because close ventral crops artificially inflate MiewID cosine similarity.
6. **Symmetric `1:1` Canvas Padding Before `512×512` Resizing:** Padding elongated cutouts (e.g., Salamanders) to a `1:1` neutral grey `(128, 128, 128)` square *on the output canvas* (rather than clipping margins against original image edges) preserves spot geometry under `T.Resize((512, 512))` and guarantees consistent margins even when animals touch photo borders.
7. **Decoupling Heavy Segmentation from Re-ID Tuning:** Sequential `SAM 2 Hiera-Large` dominates preprocessing runtime (~1 s/image), whereas batched GPU extraction (`batch_size=64` + `autocast`) is orders of magnitude faster. Capping inputs at `1024 px` and caching binary PNG masks (`masks/{slug}/{image_id}.png`) enables rapid iteration on margins, backbones, and local features without re-running segmentation.
