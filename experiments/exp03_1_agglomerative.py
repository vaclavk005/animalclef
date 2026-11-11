"""Experiment 03.1: Agglomerative Clustering with Linkage & Threshold Fine-Tuning.

Refines Experiment 03:
1. Loads precomputed L2-normalized embeddings directly from disk (*_l2.npz).
2. Sweeps fine distance_threshold grid (0.10-0.90, step 0.02) and candidate linkages ('average', 'complete').
3. Selects peak (raw max) ARI values for submission generation.
4. Preserves the exact output and params format from exp03 for pipeline consistency.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import (
    DATASETS_WITH_LABELS,
    DEFAULT_SPECIES_MODELS,
    RUNS_DIR,
    evaluate,
    find_stable_param,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Constants & Hyperparameter Grids
# ---------------------------------------------------------------------------

THRESHOLD_GRID: np.ndarray = np.round(np.arange(0.10, 0.901, 0.02), 3)
CANDIDATE_LINKAGES: list[str] = ["average", "complete"]

SPECIES_L2_MODELS: dict[str, str] = {
    species: f"{base_model}_l2"
    for species, base_model in DEFAULT_SPECIES_MODELS.items()
}


# ---------------------------------------------------------------------------
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment03_1(BaseExperiment):
    """Experiment 03.1: Agglomerative Clustering with peak threshold tuning."""

    exp_id = "exp03_1_agglomerative"
    method_name = "AgglomerativeClustering (peak threshold, _l2 embeddings)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3 (_l2)"
    default_crop_mode: str = "original"
    crop_mode_per_species: dict[str, str] = {}

    @property
    def short_exp_id(self) -> str:
        """Returns canonical short experiment ID for file naming."""
        return "exp03_1"

    def get_crop_mode(self, dataset_name: str) -> str:
        """Return configured embedding crop mode for a dataset."""
        return self.crop_mode_per_species.get(dataset_name, self.default_crop_mode)

    def run_validation(
        self,
    ) -> tuple[dict[int, str], dict[str, float], dict[str, Any], str]:
        """Run validation grid sweep over distance threshold and linkages per species."""
        predictions: dict[int, str] = {}
        best_thresholds: dict[str, float] = {}
        best_linkages: dict[str, str] = {}
        curve_data: dict[str, dict[str, Any]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            l2_model = SPECIES_L2_MODELS.get(dataset_name, "megadescriptor_l2")
            crop_mode = self.get_crop_mode(dataset_name)
            features, img_ids, true_labels = self.get_query(
                dataset_name, model=l2_model, crop_mode=crop_mode
            )

            # Cosine distance on pre-normalized L2 embeddings
            sim_matrix = features @ features.T
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
            np.fill_diagonal(dist_matrix, 0.0)

            condensed_dist = squareform(dist_matrix, checks=False)

            best_linkage = "average"
            best_raw_ari = -1.0
            best_raw_thresh = float(THRESHOLD_GRID[0])
            best_raw_idx = 0
            best_stable_thresh = float(THRESHOLD_GRID[0])
            best_stable_ari = -1.0
            linkage_curves: dict[str, dict[str, Any]] = {}

            # Sweep candidate linkages
            for link in CANDIDATE_LINKAGES:
                Z = linkage(condensed_dist, method=link)
                ari_scores: list[float] = []

                for thresh in THRESHOLD_GRID:
                    cluster_labels = fcluster(Z, t=float(thresh), criterion="distance")
                    ari = adjusted_rand_score(true_labels, cluster_labels)
                    ari_scores.append(float(ari))

                ari_arr = np.array(ari_scores)
                raw_idx = int(np.argmax(ari_arr))
                raw_t = float(THRESHOLD_GRID[raw_idx])
                raw_ari = float(ari_arr[raw_idx])

                stable_t, stable_idx, smoothed = find_stable_param(THRESHOLD_GRID, ari_arr)
                stable_ari = float(ari_arr[stable_idx])

                linkage_curves[link] = {
                    "raw_ari": ari_arr.tolist(),
                    "smoothed_ari": smoothed.tolist(),
                    "raw_best_idx": raw_idx,
                    "raw_best_thresh": raw_t,
                    "raw_best_ari": raw_ari,
                    "stable_idx": stable_idx,
                    "stable_thresh": float(stable_t),
                    "stable_ari": stable_ari,
                }

                # Select winning linkage based on peak ARI
                if raw_ari > best_raw_ari:
                    best_raw_ari = raw_ari
                    best_linkage = link
                    best_raw_thresh = raw_t
                    best_raw_idx = raw_idx
                    best_stable_thresh = float(stable_t)
                    best_stable_ari = stable_ari

            # Use peak (raw best) threshold for cluster prediction
            chosen_thresh = best_raw_thresh
            best_thresholds[dataset_name] = round(chosen_thresh, 3)
            best_linkages[dataset_name] = best_linkage

            model = AgglomerativeClustering(
                metric="precomputed",
                linkage=best_linkage,
                distance_threshold=chosen_thresh,
                n_clusters=None,
            )
            final_labels = model.fit_predict(dist_matrix)

            print(
                f"  {dataset_name} [{crop_mode}]: "
                f"linkage={best_linkage}, "
                f"peak_thresh={chosen_thresh:.3f} (ARI={best_raw_ari:.4f}), "
                f"stable_thresh={best_stable_thresh:.3f} (ARI={best_stable_ari:.4f})"
            )

            curve_data[dataset_name] = {
                "threshold_values": THRESHOLD_GRID.tolist(),
                "linkages": linkage_curves,
                "chosen_linkage": best_linkage,
                "chosen_thresh": chosen_thresh,
                "raw_best_idx": best_raw_idx,
            }

            for img_id, label in zip(img_ids, final_labels):
                predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

        scores = evaluate(predictions, self.val_splits, self.metadata)

        # Output format identical to exp03
        params: dict[str, Any] = {
            "threshold_per_species": best_thresholds,
            "linkage_per_species": best_linkages,
            "linkage": "average",
            "threshold_grid": "0.10-0.90 (step 0.02, 41 steps)",
            "selection": "peak",
        }
        notes = "AgglomerativeClustering with pre-normalized *_l2 embeddings, peak threshold selection"

        print(f"\n{'='*60}")
        print(f"Experiment: {self.exp_id}")
        print(f"Tuned thresholds: {best_thresholds}")
        print(f"Scores: {scores}")
        print(f"{'='*60}\n")

        _save_curve_plots(self.exp_id, curve_data)

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using tuned peak distance thresholds."""
        thresholds = params.get("threshold_per_species", {})
        linkages = params.get("linkage_per_species", {})
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            l2_model = SPECIES_L2_MODELS.get(dataset_name, "megadescriptor_l2")
            crop_mode = self.get_crop_mode(dataset_name)
            test_features, test_img_ids = self.load_test_features(
                dataset_name, model=l2_model, crop_mode=crop_mode
            )

            sim_matrix = test_features @ test_features.T
            dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
            np.fill_diagonal(dist_matrix, 0.0)

            default_thresh = 0.29 if dataset_name == "TexasHornedLizards" else 0.38
            thresh = float(thresholds.get(dataset_name, default_thresh))
            link = linkages.get(dataset_name, params.get("linkage", "average"))

            model = AgglomerativeClustering(
                metric="precomputed",
                linkage=link,
                distance_threshold=thresh,
                n_clusters=None,
            )
            labels = model.fit_predict(dist_matrix)

            print(
                f"  {dataset_name:20s} [{crop_mode:8s}]: {len(test_img_ids)} test images -> "
                f"{len(np.unique(labels))} clusters (thresh={thresh:.3f})"
            )
            formatted = [f"cluster_{dataset_name}_{lbl}" for lbl in labels]
            test_preds[dataset_name] = (test_img_ids, formatted)

        return test_preds


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------


def _save_curve_plots(
    exp_id: str,
    curve_data: dict[str, dict[str, Any]],
) -> None:
    """Save per-species ARI-vs-threshold curve plots matching exp03 style."""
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
        chosen_link = data["chosen_linkage"]
        chosen_t = data["chosen_thresh"]
        res = data["linkages"][chosen_link]

        raw = res["raw_ari"]
        smooth = res["smoothed_ari"]
        raw_best = res["raw_best_idx"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresh_vals, raw, alpha=0.4, label=f"Raw ARI ({chosen_link})", color="steelblue")
        ax.plot(thresh_vals, smooth, linewidth=2, label=f"Smoothed ARI ({chosen_link})", color="darkblue")

        # Also show the alternate linkage if available
        for alt_link, alt_res in data["linkages"].items():
            if alt_link != chosen_link:
                ax.plot(
                    thresh_vals,
                    alt_res["raw_ari"],
                    alpha=0.3,
                    linestyle=":",
                    color="tab:orange",
                    label=f"Raw ARI ({alt_link})",
                )

        ax.axvline(
            chosen_t,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Peak max (t={chosen_t:.3f}, ARI={raw[raw_best]:.4f})",
        )

        ax.set_xlabel("distance_threshold")
        ax.set_ylabel("ARI")
        ax.set_title(f"{dataset_name} — ARI vs threshold (Agglomerative {chosen_link}, Peak Selection)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


def main() -> None:
    """CLI entrypoint."""
    Experiment03_1().cli()


if __name__ == "__main__":
    main()
