# AnimalCLEF 2026: Competition Overview

[Kaggle Competition: AnimalCLEF 2026 (ZČU FAV)](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav)

## 1. Challenge Summary
AnimalCLEF 2026 targets individual animal re-identification in a realistic, open-set field setup combining **Lookup + Discovery**. 

Unlike standard closed-set re-identification where all test identities are assumed to exist in a catalog, field wildlife monitoring frequently encounters previously unseen individuals. The pipeline must:
1. **Lookup**: Match test instances to known individuals present in the reference training catalog when confidence is high.
2. **Discovery**: Group remaining test instances into distinct novel individual clusters when they do not match any known catalog identity.

---

## 2. Species Breakdown

| Species | Common Name | Train Data (Catalog) | Test Split | Task Setup |
|---|---|---|---|---|
| `LynxID2025` (*Lynx lynx*) | Eurasian Lynx | Yes | Yes | Lookup + Discovery |
| `SalamanderID2025` (*Salamandra salamandra*) | Fire Salamander | Yes | Yes | Lookup + Discovery |
| `SeaTurtleID2022` (*Caretta caretta*) | Loggerhead Sea Turtle | Yes | Yes | Lookup + Discovery |
| `TexasHornedLizards` (*Phrynosoma cornutum*) | Texas Horned Lizard | **No** | Yes | **Discovery Only** |

> **Note on Texas Horned Lizards**: No training catalog is provided for `TexasHornedLizards`. All test samples for this species must be grouped solely via the Discovery pipeline.
>
> **External Data**: Participants may leverage the WildlifeReID-10k dataset via the `WildlifeDatasets` library.

---

## 3. Evaluation Metric: Adjusted Rand Index (ARI)

Submissions are evaluated using the **Adjusted Rand Index (ARI)**, which measures the agreement between predicted groupings and ground truth:

$$\text{ARI} = \frac{\text{RI} - \mathbb{E}[\text{RI}]}{\max(\text{RI}) - \mathbb{E}[\text{RI}]}$$

Key characteristics:
- Measures grouping accuracy independent of arbitrary cluster labels.
- Bounded above by $1.0$ (perfect clustering), with expected score $0.0$ for random assignment.
- **Symmetric penalty**: Penalizes both:
  - **Over-clustering** (splitting one individual into multiple clusters).
  - **Under-clustering** (merging different individuals into the same cluster).

---

## 4. Submission CSV Format

Submissions must be a 2-column CSV matching the order and row count of `sample_submission.csv`:

```csv
image_id,cluster
3,cluster_LynxID2025_71
5,cluster_LynxID2025_0
12,cluster_LynxID2025_72
```

### Cluster Label Naming Rules
Cluster identifiers must strictly follow the prefix convention per species:
- `cluster_LynxID2025_{idx}`
- `cluster_SalamanderID2025_{idx}`
- `cluster_SeaTurtleID2022_{idx}`
- `cluster_TexasHornedLizards_{idx}`

Images assigned the same cluster identifier string are evaluated as belonging to the same individual.

---

## 5. Course Deliverables
As specified in the MPV Starting Pack (`QuickstartPack_2026.pdf`):
- **Presentation**: Technical presentation of methodology, experiments, and results.
- **Reproducible Repository**: Clean Git repository with documented setup and code.
- **Model / Artifacts**: Trained models / embeddings / extraction pipeline.
- **Performance**: Competitive ARI score on leaderboard.
