# AnimalCLEF 2026: Project Progress & Experimentation Report

**Course:** MPV (Metody počítačového vidění), Faculty of Applied Sciences (FAV), University of West Bohemia (ZČU)  
**Author:** Václav Kučera  
**Task:** Individual Animal Re-Identification (Lookup + Discovery)  
**Metric:** Adjusted Rand Index (ARI)  

---

## 1. Executive Summary & Progression

I developed an iterative open-set animal re-identification framework addressing both **Lookup** (matching to known catalog individuals) and **Discovery** (clustering novel individuals). The system progressed from a naive DBSCAN starter baseline (**0.3298 mean ARI**) to an orientation-aware, margin-filtered two-phase pipeline (**0.4494 mean ARI**), achieving a **+36.3% relative improvement**.

### Experiments Summary Table

| ID | Method / Architecture | Features | Key Parameters / Strategy | Lynx | Salamander | Turtle | Mean ARI | $\Delta$ vs Base |
|---|---|---|---|---|---|---|---|---|
| **`exp01`** | DBSCAN Baseline | MegaDescriptor-L / MiewID | Default starter `eps`, $min\_samples=2$ | 0.0399 | 0.1120 | 0.8374 | **0.3298** | — |
| **`exp02`** | Tuned DBSCAN | MegaDescriptor-L / MiewID | Per-species `eps` sweep, smoothed plateau | 0.1910 | 0.1069 | 0.8184 | **0.3721** | +0.0423 |
| **`exp03`** | Agglomerative Clustering | MegaDescriptor-L / MiewID | Linkage `average`, smoothed plateau | 0.2406 | 0.1175 | 0.8427 | **0.4003** | +0.0705 |
| **`exp04`** | HDBSCAN | MegaDescriptor-L / MiewID | Tuned $min\_cluster\_size$, `cluster_selection_epsilon` | 0.2020 | 0.1141 | 0.8705 | **0.3955** | +0.0657 |
| **`exp05`** | Two-Phase (Lookup + Discovery) | MegaDescriptor-L / MiewID | 1-NN cosine lookup ($\tau_{lookup}$) + `exp03` discovery | 0.2824 | 0.1209 | 0.8421 | **0.4152** | +0.0854 |
| **`exp06`** | Margin-Aware Two-Phase | MegaDescriptor-L / MiewID | Lowe's margin ($s_1 - s_2 \ge \delta$) + `exp03` discovery | 0.2918 | 0.1240 | 0.8421 | **0.4193** | +0.0895 |
| **`exp07`** | Orientation-Aware Two-Phase | MegaDescriptor-L / MiewID | Mask cross-orientation matches + orientation split discovery | 0.2871 | 0.1330 | 0.8425 | **0.4208** | +0.0910 |
| **`exp03_1`** | Agglomerative Fine-Tuned | MegaDescriptor-L / MiewID (`_l2`) | Peak threshold + linkage sweep (`average`/`complete`) | 0.2509 | 0.1250 | 0.8652 | **0.4137** | +0.0839 |
| **`exp07_1`** | **Orientation-Aware Two-Phase (Peak)** | **MegaDescriptor-L / MiewID (`_l2`)** | **Margin lookup + `exp03_1` peak discovery thresholds** | **0.3493** | **0.1340** | **0.8647** | **0.4494** | **+0.1196** |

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
  * Lynx ARI climbed to **`0.3493`** and SeaTurtle to **`0.8647`**, establishing the current peak score of **`0.4494 mean ARI`**.

---

## 4. Current Work: SAM 2 Segmentation & ROI Extraction

Current work focuses on image-level preprocessing to eliminate background noise and viewpoint distortions:
* **SAM 2 (Hiera-Large) Segmentation:** Automated instance segmentation using center/corner prompt anchors, morphological mask cleaning, and tight bounding box extraction (`salamander` and `horned_lizard`).
* **Texas Horned Lizard Ventral ROI:** Isolating the diagnostic ventral (stomach) oval spot pattern (`rx ~ 0.32 W`, `ry ~ 0.28 H`), eliminating limbs, head spines, and substrate clutter.
* **Next Target (`exp08`):** Extract fine-grained embeddings on SAM 2 segmented crops to break through the Salamander re-ID ceiling (`~0.134`) and establish discovery clusters for `TexasHornedLizards`.

---

## 5. Key Findings for Course Presentation

1. **Clustering Algorithm Choice:** Agglomerative clustering with `average` or `complete` linkage vastly outperforms DBSCAN by eliminating transitive chaining without discarding points as noise.
2. **Threshold Selection Strategy:** Conservative plateau heuristics are vital for density-based methods (DBSCAN), but peak selection on smoothed curves is optimal for hierarchical linkage clustering (visualized in [`notebooks/plateau_threshold_selection_demo.ipynb`](../notebooks/plateau_threshold_selection_demo.ipynb)).
3. **Decoupled Architecture:** The Two-Phase (Lookup + Discovery) framework with Lowe's ambiguity margin is strictly superior to monolithic clustering for open-set animal re-ID.
4. **Viewpoint Constraints:** Enforcing orientation compatibility prevents false-positive catalog associations across distinct camera perspectives.
