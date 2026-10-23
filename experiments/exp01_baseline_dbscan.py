"""Experiment 01: Baseline DBSCAN (starter notebook replication).

Replicates the exact approach from the starter notebook:
- Cosine similarity -> distance via ``(max - max(sim, 0)) / max``
- DBSCAN with min_samples=2 and per-species eps from starter
- Noise points (label -1) relabeled as individual clusters
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from experiments.validator import (
    DATASETS_WITH_LABELS,
    evaluate,
    get_or_create_split,
    get_query_embeddings,
    load_metadata,
    log_experiment,
    save_run_artifacts,
)

# ---------------------------------------------------------------------------
# Starter-notebook helpers (exact replication)
# ---------------------------------------------------------------------------

EPS_OPT: dict[str, float] = {
    "LynxID2025": 0.3,
    "SalamanderID2025": 0.2,
    "SeaTurtleID2022": 0.4,
}


def relabel_negatives(labels: np.ndarray) -> np.ndarray:
    """Relabel DBSCAN noise points (-1) as unique singleton clusters."""
    labels = labels.copy()
    neg_idx = np.where(labels == -1)[0]
    new_labels = np.arange(labels.max() + 1, labels.max() + 1 + len(neg_idx))
    labels[neg_idx] = new_labels
    return labels


def run_dbscan(similarity: np.ndarray, eps: float) -> np.ndarray:
    """Run DBSCAN on a similarity matrix (starter-notebook distance transform)."""
    distance = (np.max(similarity) - np.maximum(similarity, 0)) / np.max(similarity)
    clustering = DBSCAN(eps=eps, metric="precomputed", min_samples=2)
    clusters = clustering.fit(distance)
    return relabel_negatives(clusters.labels_)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    metadata = load_metadata()
    val_splits = get_or_create_split(metadata)
    predictions: dict[int, str] = {}

    for dataset_name in DATASETS_WITH_LABELS:
        features, img_ids, _ = get_query_embeddings(dataset_name, val_splits[dataset_name])

        sim_matrix = cosine_similarity(features)
        eps = EPS_OPT[dataset_name]
        labels = run_dbscan(sim_matrix, eps)

        for img_id, label in zip(img_ids, labels):
            predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

    scores = evaluate(predictions, val_splits, metadata)

    exp_id = "exp01_baseline_dbscan"
    params = {"eps_per_species": EPS_OPT, "min_samples": 2}
    notes = "Exact starter notebook replication: DBSCAN min_samples=2, per-species eps, relabel noise"

    print(f"\n{'='*60}")
    print(f"Experiment: {exp_id}")
    print(f"Scores: {scores}")
    print(f"{'='*60}\n")

    log_experiment(
        exp_id=exp_id,
        method="DBSCAN",
        features="MegaDescriptor-L-384 / MiewID-MSv3",
        params=params,
        scores=scores,
        notes=notes,
    )
    save_run_artifacts(exp_id, predictions, scores, params, notes)


if __name__ == "__main__":
    main()
