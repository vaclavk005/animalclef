"""Experiment 04: HDBSCAN with per-species hyperparameter tuning and stable plateau selection.

Uses Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN):
- Employs per-species structural parameters (min_cluster_size, cluster_selection_method)
  tailored to dataset density and cluster size characteristics:
  - LynxID2025: min_cluster_size=2, method='eom'
  - SalamanderID2025: min_cluster_size=2, method='leaf' (tailored for tiny clusters/singletons)
  - SeaTurtleID2022: min_cluster_size=3, method='leaf' (fine-grained leaf selection)
  - TexasHornedLizards: min_cluster_size=2, method='eom'
- Sweeps cluster_selection_epsilon per species from 0.0 (pure HDBSCAN) to 0.65 on precomputed
  cosine distances (clipped: 1 - cosine_similarity).
- Relabels noise points (-1) as individual unique singleton clusters.
- Selects conservative parameters using smoothed plateau detection (find_stable_param)
  with lower 25th percentile bias (over-clustering bias, safer for ARI).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN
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
# Species-specific structural configuration
# ---------------------------------------------------------------------------

SPECIES_CONFIGS: dict[str, dict[str, Any]] = {
    "LynxID2025": {
        "min_cluster_size": 2,
        "min_samples": None,
        "cluster_selection_method": "eom",
    },
    "SalamanderID2025": {
        "min_cluster_size": 2,
        "min_samples": None,
        "cluster_selection_method": "leaf",
    },
    "SeaTurtleID2022": {
        "min_cluster_size": 3,
        "min_samples": None,
        "cluster_selection_method": "leaf",
    },
    "TexasHornedLizards": {
        "min_cluster_size": 2,
        "min_samples": None,
        "cluster_selection_method": "eom",
    },
}

# Grid for cluster_selection_epsilon (0.0 = pure HDBSCAN hierarchy extraction)
EPS_GRID = np.linspace(0.0, 0.65, 66)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def relabel_negatives(labels: np.ndarray) -> np.ndarray:
    """Relabel HDBSCAN noise points (-1) as unique singleton clusters.

    Args:
        labels: 1D array of cluster labels where noise is represented by -1.

    Returns:
        1D array with noise labels replaced by unique non-negative integer IDs.
    """
    labels = labels.copy()
    neg_idx = np.where(labels == -1)[0]
    if len(neg_idx) > 0:
        start_id = labels.max() + 1 if labels.max() >= 0 else 0
        new_labels = np.arange(start_id, start_id + len(neg_idx))
        labels[neg_idx] = new_labels
    return labels


def run_hdbscan(
    dist_matrix: np.ndarray,
    min_cluster_size: int = 2,
    min_samples: int | None = None,
    cluster_selection_epsilon: float = 0.0,
    cluster_selection_method: str = "eom",
) -> np.ndarray:
    """Run HDBSCAN on a precomputed distance matrix and relabel noise points.

    Args:
        dist_matrix: Precomputed pairwise distance matrix of shape (n_samples, n_samples).
        min_cluster_size: Minimum size of clusters to extract.
        min_samples: Number of samples in a neighborhood for a core point (None = min_cluster_size).
        cluster_selection_epsilon: Distance threshold below which clusters are merged.
        cluster_selection_method: Cluster selection method ('eom' or 'leaf').

    Returns:
        1D array of assigned cluster labels with noise points relabeled as singletons.
    """
    clustering = HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=float(cluster_selection_epsilon),
        cluster_selection_method=cluster_selection_method,
    )
    raw_labels = clustering.fit_predict(dist_matrix)
    return relabel_negatives(raw_labels)


# ---------------------------------------------------------------------------
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment04(BaseExperiment):
    """Experiment 04: HDBSCAN with per-species hyperparameter tuning."""

    exp_id = "exp04_hdbscan"
    method_name = "HDBSCAN (tuned per species)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3"

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        """Execute validation sweeps over cluster_selection_epsilon for each species."""
        predictions: dict[int, str] = {}
        best_eps_per_species: dict[str, float] = {}
        pure_hdbscan_ari: dict[str, float] = {}
        curve_data: dict[str, dict[str, Any]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            features, img_ids, true_labels = self.get_query(dataset_name)
            sim_matrix = cosine_similarity(features)
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

            cfg = SPECIES_CONFIGS[dataset_name]
            mcs = cfg["min_cluster_size"]
            ms = cfg["min_samples"]
            method = cfg["cluster_selection_method"]

            # Sweep cluster_selection_epsilon and evaluate ARI
            ari_scores: list[float] = []
            for eps in EPS_GRID:
                labels = run_hdbscan(
                    dist_matrix=dist_matrix,
                    min_cluster_size=mcs,
                    min_samples=ms,
                    cluster_selection_epsilon=eps,
                    cluster_selection_method=method,
                )
                ari = float(adjusted_rand_score(true_labels, labels))
                ari_scores.append(ari)

            ari_arr = np.array(ari_scores)
            raw_best_idx = int(np.argmax(ari_arr))
            pure_hdbscan_ari[dataset_name] = round(float(ari_arr[0]), 4)

            # Stable plateau selection (conservative lower 25th percentile of plateau)
            chosen_eps, chosen_idx, smoothed = find_stable_param(EPS_GRID, ari_arr)

            final_labels = run_hdbscan(
                dist_matrix=dist_matrix,
                min_cluster_size=mcs,
                min_samples=ms,
                cluster_selection_epsilon=chosen_eps,
                cluster_selection_method=method,
            )
            best_eps_per_species[dataset_name] = round(chosen_eps, 3)

            print(
                f"  {dataset_name} (mcs={mcs}, method={method}): "
                f"pure_HDBSCAN_ARI={ari_arr[0]:.4f}, "
                f"raw_best_eps={EPS_GRID[raw_best_idx]:.3f} (ARI={ari_arr[raw_best_idx]:.4f}), "
                f"stable_eps={chosen_eps:.3f} (ARI={ari_arr[chosen_idx]:.4f})"
            )

            curve_data[dataset_name] = {
                "eps_values": EPS_GRID.tolist(),
                "raw_ari": ari_arr.tolist(),
                "smoothed_ari": smoothed.tolist(),
                "raw_best_idx": raw_best_idx,
                "chosen_idx": chosen_idx,
                "min_cluster_size": mcs,
                "cluster_selection_method": method,
            }

            for img_id, label in zip(img_ids, final_labels):
                predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params: dict[str, Any] = {
            "species_configs": SPECIES_CONFIGS,
            "eps_per_species": best_eps_per_species,
            "cluster_selection_epsilon_per_species": best_eps_per_species,
            "eps_grid": f"{EPS_GRID[0]:.2f}-{EPS_GRID[-1]:.2f} ({len(EPS_GRID)} steps)",
            "selection": "smoothed plateau, conservative (lower 25th pct)",
            "pure_hdbscan_ari": pure_hdbscan_ari,
        }
        notes = "HDBSCAN with per-species min_cluster_size, epsilon grid search, stable plateau selection"

        print(f"\n{'='*60}")
        print(f"Experiment: {self.exp_id}")
        print(f"Species configs: {SPECIES_CONFIGS}")
        print(f"Tuned epsilons: {best_eps_per_species}")
        print(f"Pure HDBSCAN baseline ARI: {pure_hdbscan_ari}")
        print(f"Validation Scores: {scores}")
        print(f"{'='*60}\n")

        _save_curve_plots(self.exp_id, curve_data)

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using tuned HDBSCAN hyperparameters."""
        eps_dict = params.get("eps_per_species", {})
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            test_features, test_img_ids = self.load_test_features(dataset_name)
            sim_matrix = cosine_similarity(test_features)
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

            cfg = SPECIES_CONFIGS.get(
                dataset_name,
                {"min_cluster_size": 2, "min_samples": None, "cluster_selection_method": "eom"},
            )
            eps = float(eps_dict.get(dataset_name, 0.0))

            labels = run_hdbscan(
                dist_matrix=dist_matrix,
                min_cluster_size=cfg["min_cluster_size"],
                min_samples=cfg.get("min_samples"),
                cluster_selection_epsilon=eps,
                cluster_selection_method=cfg.get("cluster_selection_method", "eom"),
            )
            formatted = [f"cluster_{dataset_name}_{lbl}" for lbl in labels]
            test_preds[dataset_name] = (test_img_ids, formatted)

        return test_preds


def _save_curve_plots(exp_id: str, curve_data: dict[str, dict[str, Any]]) -> None:
    """Save per-species ARI-vs-epsilon curve plots.

    Args:
        exp_id: Experiment identifier for naming and artifact directory resolution.
        curve_data: Dictionary mapping dataset names to plotting arrays and indices.
    """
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
        eps_vals = data["eps_values"]
        raw = data["raw_ari"]
        smooth = data["smoothed_ari"]
        raw_best = data["raw_best_idx"]
        chosen = data["chosen_idx"]
        mcs = data.get("min_cluster_size", 2)
        method = data.get("cluster_selection_method", "eom")

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(eps_vals, raw, alpha=0.4, label="Raw ARI", color="steelblue")
        ax.plot(eps_vals, smooth, linewidth=2, label="Smoothed ARI", color="darkblue")
        ax.axvline(
            eps_vals[raw_best],
            color="red",
            linestyle=":",
            alpha=0.7,
            label=f"Raw max (eps={eps_vals[raw_best]:.3f})",
        )
        ax.axvline(
            eps_vals[chosen],
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Chosen stable (eps={eps_vals[chosen]:.3f})",
        )
        ax.set_xlabel("cluster_selection_epsilon")
        ax.set_ylabel("ARI")
        ax.set_title(
            f"{dataset_name} — ARI vs cluster_selection_epsilon (HDBSCAN mcs={mcs}, method={method})"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


def main() -> None:
    Experiment04().cli()


if __name__ == "__main__":
    main()
