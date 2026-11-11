# AnimalCLEF 2026: Project Progress & Experimentation Report

**Course:** MPV (Metody počítačového vidění), Faculty of Applied Sciences (FAV), University of West Bohemia (ZČU)  
**Author:** Václav Kučera  
**Task:** Individual Animal Re-Identification (Lookup + Discovery)  
**Metric:** Adjusted Rand Index (ARI)  

---

## 1. Executive Summary & Progression

I developed an iterative open-set animal re-identification framework addressing both **Lookup** (matching to known catalog individuals) and **Discovery** (clustering novel individuals). The system progressed from a naive DBSCAN starter baseline (**0.3298 mean ARI**) to a cropped orientation-aware two-phase pipeline (**0.4532 mean ARI**), achieving a **+37.4% relative improvement**.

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
| **`exp07_1`** | Orientation-Aware Two-Phase (Peak) | MegaDescriptor-L / MiewID (`_l2`) | Margin lookup + `exp03_1` peak discovery thresholds | 0.3493 | 0.1340 | 0.8647 | **0.4494** | +0.1196 |
| **`exp03_2`** | Agglomerative (`cropped` `_l2`) | Cropped Lynx/Sal (`_l2`); orig Turtle | Peak threshold sweep on cropped embeddings | 0.3124 | 0.1246 | 0.8652 | **0.4341** | +0.1043 |
| **`exp03_3`** | Agglomerative (`masked` `_l2`) | Masked Lynx/Sal (`_l2`); orig Turtle | Peak threshold sweep on `(128,128,128)` grey cutouts | 0.3221 | 0.1141 | 0.8652 | **0.4338** | +0.1041 |
| **`exp07_2`** | **Orientation-Aware (`cropped` `_l2`)** | **Cropped `_l2` (orig Turtle)** | **Orientation lookup + `exp03_2` peak discovery** | **0.3603** | **0.1347** | 0.8647 | **0.4532** | **+0.1235** |
| **`exp07_3`** | Orientation-Aware (`masked` `_l2`) | Masked `_l2` (orig Turtle) | Orientation lookup + `exp03_3` peak discovery | 0.3520 | 0.1066 | 0.8647 | **0.4411** | +0.1113 |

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
* **Eurasian Lynx ([`notebooks/lynx_cropping_colab.ipynb`](../notebooks/lynx_cropping_colab.ipynb)):** Border-connected black-background masking (`BLACK_THRESHOLD=10`, 4-connectivity flood from edges preserving dark interior fur/eyes) + 3% margin tight cropping (`cropped`) and neutral grey `(128, 128, 128)` replacement (`masked`). Tight border cropping lifted standalone Agglomerative Lynx ARI from `0.2509` to `0.3124` (`exp03_2`), grey masking reached `0.3221` (`exp03_3`), and the orientation-aware `cropped` pipeline (`exp07_2`) achieved **`0.3603` ARI** (`86.3%` lookup precision vs `81.8%` in `exp07_1`).
* **Fire Salamander ([`notebooks/sam2_salamanders_colab.ipynb`](../notebooks/sam2_salamanders_colab.ipynb)):** Automated SAM 2 (Hiera-Large) segmentation prompted by top-3 central circular yellow spot distance-transform peaks (`circularity >= 0.20`) and 4 corner negative anchors. Natural tight crops matched/edged past uncropped images in two-phase evaluation (`0.1347` in `exp07_2` vs `0.1340` in `exp07_1`), while synthetic grey cutout edges degraded Salamander matching (`0.1141` in `exp03_3`, `0.1066` in `exp07_3`, with `tau` clipped at the `0.760` lower grid boundary).
* **Texas Horned Lizard ([`notebooks/sam2_horned_lizards_colab.ipynb`](../notebooks/sam2_horned_lizards_colab.ipynb)):** SAM 2 (Hiera-Large) with 5 cross-torso positive anchors and 6 border negative anchors (`pad_side=100`, corners `pad=2`) isolating the enlarged central ventral spot ROI (`rx = 0.37 W`, `ry = 0.32 H`). On unlabelled test `miewid_l2` embeddings, cropping increased maximum pairwise similarity from `0.913` (`original`) to `0.957` (`cropped`) while widening separation (`0.520 ± 0.088` vs `0.449 ± 0.126`).
* **Combined Best Validation Score (`exp07_2`):** Tight `cropped` `_l2` embeddings (`original` SeaTurtle) pushed mean validation ARI to **`0.4532`**, outperforming both uncropped `exp07_1` (`0.4494`) and uniform `masked` `exp07_3` (`0.4411`).

---

## 4. Key Findings for Course Presentation

1. **Clustering Algorithm Choice:** Agglomerative clustering with `average` or `complete` linkage vastly outperforms DBSCAN by eliminating transitive chaining without discarding points as noise.
2. **Threshold Selection Strategy:** Conservative plateau heuristics are vital for density-based methods (DBSCAN), but peak selection on smoothed curves is optimal for hierarchical linkage clustering (visualized in [`notebooks/plateau_threshold_selection_demo.ipynb`](../notebooks/plateau_threshold_selection_demo.ipynb)).
3. **Decoupled Architecture:** The Two-Phase (Lookup + Discovery) framework with Lowe's ambiguity margin is strictly superior to monolithic clustering for open-set animal re-ID.
4. **Viewpoint Constraints:** Enforcing orientation compatibility prevents false-positive catalog associations across distinct camera perspectives.
5. **Species-Dependent Preprocessing Impact:** Removing empty letterbox padding improves Lynx (`+0.0615` in Agglomerative, `+0.0110` in Two-Phase) and tightens lizard ventral focus, while natural background crops (`cropped`) avoid artificial silhouette edge artifacts that hurt Salamander Lookup (`0.1347` `cropped` vs `0.1066` `masked`).
