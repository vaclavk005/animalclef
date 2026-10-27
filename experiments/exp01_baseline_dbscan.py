"""Experiment 01: Baseline DBSCAN (starter notebook replication).

Replicates the exact approach from the starter notebook:
- Cosine similarity -> distance via ``(max - max(sim, 0)) / max``
- DBSCAN with min_samples=2 and per-species eps from starter
- Noise points (label -1) relabeled as individual clusters
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import (
    DATASETS_WITH_LABELS,
    evaluate,
)

# ---------------------------------------------------------------------------
# Starter-notebook helpers (exact replication)
# ---------------------------------------------------------------------------

EPS_OPT: dict[str, float] = {
    "LynxID2025": 0.3,
    "SalamanderID2025": 0.2,
    "SeaTurtleID2022": 0.4,
    "TexasHornedLizards": 0.24,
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
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment01(BaseExperiment):
    """Experiment 01: Baseline DBSCAN replicating starter notebook settings."""

    exp_id = "exp01_baseline_dbscan"
    method_name = "DBSCAN (Starter Baseline)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3"

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        """Run validation on query split using starter eps parameters."""
        predictions: dict[int, str] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            features, img_ids, _ = self.get_query(dataset_name)
            sim_matrix = cosine_similarity(features)
            eps = EPS_OPT[dataset_name]
            labels = run_dbscan(sim_matrix, eps)

            for img_id, label in zip(img_ids, labels):
                predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params = {"eps_per_species": EPS_OPT, "min_samples": 2}
        notes = "Exact starter notebook replication: DBSCAN min_samples=2, per-species eps, relabel noise"

        print(f"\n{'='*60}")
        print(f"Experiment: {self.exp_id}")
        print(f"Scores: {scores}")
        print(f"{'='*60}\n")

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test inference using starter eps values."""
        eps_dict = params.get("eps_per_species", EPS_OPT)
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            test_features, test_img_ids = self.load_test_features(dataset_name)
            sim_matrix = cosine_similarity(test_features)
            eps = float(eps_dict.get(dataset_name, 0.24))
            labels = run_dbscan(sim_matrix, eps)
            formatted = [f"cluster_{dataset_name}_{lbl}" for lbl in labels]
            test_preds[dataset_name] = (test_img_ids, formatted)

        return test_preds


def main() -> None:
    Experiment01().cli()


if __name__ == "__main__":
    main()
