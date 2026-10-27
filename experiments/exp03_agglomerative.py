"""Experiment 03: Agglomerative Clustering with average linkage.

Replaces DBSCAN with AgglomerativeClustering (linkage='average'),
sweeping distance_threshold per species. Average linkage avoids the
chaining effect that DBSCAN with min_samples=2 can suffer from.

Uses smoothed plateau selection with conservative bias (smaller threshold
= more clusters = over-clustering = safer).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import (
    DATASETS_WITH_LABELS,
    RUNS_DIR,
    evaluate,
    find_stable_param,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

THRESHOLD_GRID = np.linspace(0.05, 0.65, 61)


# ---------------------------------------------------------------------------
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment03(BaseExperiment):
    """Experiment 03: Agglomerative Clustering (average linkage) with threshold tuning."""

    exp_id = "exp03_agglomerative_average"
    method_name = "AgglomerativeClustering (linkage=average)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3"

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        """Run validation grid sweep over distance threshold for each species."""
        predictions: dict[int, str] = {}
        best_params: dict[str, float] = {}
        curve_data: dict[str, dict[str, Any]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            features, img_ids, true_labels = self.get_query(dataset_name)
            sim_matrix = cosine_similarity(features)
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

            # Sweep thresholds and record ARI
            ari_scores: list[float] = []
            for thresh in THRESHOLD_GRID:
                model = AgglomerativeClustering(
                    metric="precomputed",
                    linkage="average",
                    distance_threshold=float(thresh),
                    n_clusters=None,
                )
                labels = model.fit_predict(dist_matrix)
                ari = adjusted_rand_score(true_labels, labels)
                ari_scores.append(float(ari))

            ari_arr = np.array(ari_scores)
            raw_best_idx = int(np.argmax(ari_arr))

            # Stable plateau selection
            chosen_thresh, chosen_idx, smoothed = find_stable_param(THRESHOLD_GRID, ari_arr)

            model = AgglomerativeClustering(
                metric="precomputed",
                linkage="average",
                distance_threshold=chosen_thresh,
                n_clusters=None,
            )
            final_labels = model.fit_predict(dist_matrix)
            best_params[dataset_name] = round(chosen_thresh, 3)

            print(
                f"  {dataset_name}: "
                f"raw_best_thresh={THRESHOLD_GRID[raw_best_idx]:.3f} (ARI={ari_arr[raw_best_idx]:.4f}), "
                f"stable_thresh={chosen_thresh:.3f} (ARI={ari_arr[chosen_idx]:.4f})"
            )

            curve_data[dataset_name] = {
                "threshold_values": THRESHOLD_GRID.tolist(),
                "raw_ari": ari_arr.tolist(),
                "smoothed_ari": smoothed.tolist(),
                "raw_best_idx": raw_best_idx,
                "chosen_idx": chosen_idx,
            }

            for img_id, label in zip(img_ids, final_labels):
                predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params: dict[str, Any] = {
            "threshold_per_species": best_params,
            "linkage": "average",
            "threshold_grid": "0.05-0.65 (61 steps)",
            "selection": "smoothed plateau, conservative (lower 25th pct)",
        }
        notes = "AgglomerativeClustering average linkage, stable plateau selection"

        print(f"\n{'='*60}")
        print(f"Experiment: {self.exp_id}")
        print(f"Tuned thresholds: {best_params}")
        print(f"Scores: {scores}")
        print(f"{'='*60}\n")

        _save_curve_plots(self.exp_id, curve_data)

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using tuned distance thresholds."""
        thresholds = params.get("threshold_per_species", {})
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            test_features, test_img_ids = self.load_test_features(dataset_name)
            sim_matrix = cosine_similarity(test_features)
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

            default_thresh = 0.29 if dataset_name == "TexasHornedLizards" else 0.38
            thresh = float(thresholds.get(dataset_name, default_thresh))
            model = AgglomerativeClustering(
                metric="precomputed",
                linkage="average",
                distance_threshold=thresh,
                n_clusters=None,
            )
            labels = model.fit_predict(dist_matrix)
            print(
                f"  {dataset_name:20s}: {len(test_img_ids)} test images -> "
                f"{len(np.unique(labels))} clusters (thresh={thresh:.3f})"
            )
            formatted = [f"cluster_{dataset_name}_{lbl}" for lbl in labels]
            test_preds[dataset_name] = (test_img_ids, formatted)

        return test_preds


def _save_curve_plots(exp_id: str, curve_data: dict[str, dict[str, Any]]) -> None:
    """Save per-species ARI-vs-threshold curve plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping curve plots")
        return

    run_dir = RUNS_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name, data in curve_data.items():
        thresh_vals = data["threshold_values"]
        raw = data["raw_ari"]
        smooth = data["smoothed_ari"]
        raw_best = data["raw_best_idx"]
        chosen = data["chosen_idx"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresh_vals, raw, alpha=0.4, label="Raw ARI", color="steelblue")
        ax.plot(thresh_vals, smooth, linewidth=2, label="Smoothed ARI", color="darkblue")
        ax.axvline(
            thresh_vals[raw_best],
            color="red",
            linestyle=":",
            alpha=0.7,
            label=f"Raw max (t={thresh_vals[raw_best]:.3f})",
        )
        ax.axvline(
            thresh_vals[chosen],
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Chosen (t={thresh_vals[chosen]:.3f})",
        )
        ax.set_xlabel("distance_threshold")
        ax.set_ylabel("ARI")
        ax.set_title(f"{dataset_name} — ARI vs threshold (Agglomerative average)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


def main() -> None:
    Experiment03().cli()


if __name__ == "__main__":
    main()
