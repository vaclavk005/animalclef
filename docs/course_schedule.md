# MPV Course Schedule & Milestones (Weeks 1–8)

Project timeline and semester research questions for AnimalCLEF 2026 based on the MPV course specification (`QuickstartPack_2026.pdf` and `assignment.txt`).

---

## 1. Course Deliverables
- **Presentation**: Technical presentation of findings and methodology.
- **Reproducible Git Repository**: Clean codebase, environment, and pipeline.
- **Model / Artifacts**: Trained models / embeddings / extraction pipeline.
- **"Good" Performance**: Competitive Adjusted Rand Index (ARI) score on the leaderboard.

---

## 2. Semester Research Questions

Your project work aims to answer key questions highlighted in the course pack:
1. **Backbones**: Which pretrained feature extractor works best for animal re-identification? Do domain-specific models (MegaDescriptor, BioCLIP, WildlifeReID) outperform general foundation models?
2. **Local vs. Global**: Are local or global descriptors more useful, and does this depend on species? Can local matching improve a global retrieval system?
3. **Segmentation & Background**: How much does background clutter influence embeddings? Does object detection / cropping (YOLOv8, MegaDetector) improve re-ID accuracy?
4. **Species-Specific Strategies**: Should each species use a distinct representation or clustering strategy?
5. **Lookup vs. Discovery**: How should the system decide whether two images show the same individual (lookup vs. discovery threshold calibration)?
6. **Robustness**: How robust are the re-ID conclusions to clustering thresholds and linkage criteria?

---

## 3. Weekly Workflow (Suggested MPV Schedule)

### Weeks 1–2: Baseline, Embedding Space & Basic Clustering
- Run provided baseline and verify local environment (`uv`).
- Understand and formalize the Adjusted Rand Index (ARI) metric.
- Inspect and visualize the embedding space (PCA / UMAP / t-SNE) per species.
- Analyze initial failure modes (over-clustering vs. under-clustering) and establish local open-set cross-validation.

### Weeks 3–4: Pretrained Models, Crops & Preprocessing
- Compare pretrained visual models (general vs. animal-specific backbones like MegaDescriptor, BioCLIP).
- Implement and benchmark preprocessing strategies: animal detection, bounding box crops, and background removal.
- Evaluate the impact of cropping on feature representations per species.

### Weeks 5–6: Metric Learning, Fine-Tuning & Similarity Calibration
- Experiment with metric learning loss functions (ArcFace, CosFace, Triplet) on available train catalogs.
- Fine-tune backbones on species catalogs or WildlifeReID-10k.
- Calibrate similarity thresholds ($\tau_{\text{lookup}}$, $\tau_{\text{discovery}}$) and test species-specific clustering approaches.

### Weeks 7–8: Ensembling, Ablations & Final Deliverables
- Run systematic ablation studies to answer the semester research questions.
- Analyze remaining failure cases and test late similarity / feature ensembling.
- Freeze final pipeline and generate verified submission files.
- Prepare presentation slides, clean repository, and write the project report.
