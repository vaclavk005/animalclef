"""Experiment 03: Agglomerative Clustering with average linkage.

Replaces DBSCAN with AgglomerativeClustering (linkage='average'),
sweeping distance_threshold per species. Average linkage avoids the
chaining effect that DBSCAN with min_samples=2 can suffer from.

Uses smoothed plateau selection with conservative bias (smaller threshold
= more clusters = over-clustering = safer).
"""

from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

from experiments.validator import (
    DATASETS_WITH_LABELS,
    RUNS_DIR,
    evaluate,
    find_stable_param,
    get_or_create_split,
    get_query_embeddings,
    load_metadata,
    log_experiment,
    save_run_artifacts,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

THRESHOLD_GRID = np.linspace(0.05, 0.65, 61)


def main() -> None:
    metadata = load_metadata()
    val_splits = get_or_create_split(metadata)
    predictions: dict[int, str] = {}
    best_params: dict[str, float] = {}
    curve_data: dict[str, dict] = {}

    for dataset_name in DATASETS_WITH_LABELS:
        features, img_ids, true_labels = get_query_embeddings(
            dataset_name, val_splits[dataset_name]
        )
        sim_matrix = cosine_similarity(features)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

        # Sweep thresholds and record ARI
        ari_scores = []
        for thresh in THRESHOLD_GRID:
            model = AgglomerativeClustering(
                metric="precomputed",
                linkage="average",
                distance_threshold=float(thresh),
                n_clusters=None,
            )
            labels = model.fit_predict(dist_matrix)
            ari = adjusted_rand_score(true_labels, labels)
            ari_scores.append(ari)

        ari_arr = np.array(ari_scores)
        raw_best_idx = int(np.argmax(ari_arr))

        # Stable plateau selection
        chosen_thresh, chosen_idx, smoothed = find_stable_param(THRESHOLD_GRID, ari_arr)

        # Final clustering with chosen threshold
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

        # Save curve data
        curve_data[dataset_name] = {
            "threshold_values": THRESHOLD_GRID.tolist(),
            "raw_ari": ari_arr.tolist(),
            "smoothed_ari": smoothed.tolist(),
            "raw_best_idx": raw_best_idx,
            "chosen_idx": chosen_idx,
        }

        for img_id, label in zip(img_ids, final_labels):
            predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

    scores = evaluate(predictions, val_splits, metadata)

    exp_id = "exp03_agglomerative_average"
    params = {
        "threshold_per_species": best_params,
        "linkage": "average",
        "threshold_grid": "0.05-0.65 (61 steps)",
        "selection": "smoothed plateau, conservative (lower 25th pct)",
    }
    notes = "AgglomerativeClustering average linkage, stable plateau selection"

    print(f"\n{'='*60}")
    print(f"Experiment: {exp_id}")
    print(f"Tuned thresholds: {best_params}")
    print(f"Scores: {scores}")
    print(f"{'='*60}\n")

    log_experiment(
        exp_id=exp_id,
        method="AgglomerativeClustering (linkage=average)",
        features="MegaDescriptor-L-384 / MiewID-MSv3",
        params=params,
        scores=scores,
        notes=notes,
    )
    save_run_artifacts(
        exp_id, predictions, scores, params, notes,
        extra={"ari_curves": curve_data},
    )

    # Save ARI curve plots
    _save_curve_plots(exp_id, curve_data)


def _save_curve_plots(exp_id: str, curve_data: dict) -> None:
    """Save per-species ARI-vs-threshold curve plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping curve plots")
        return

    run_dir = RUNS_DIR / exp_id
    for dataset_name, data in curve_data.items():
        thresh_vals = data["threshold_values"]
        raw = data["raw_ari"]
        smooth = data["smoothed_ari"]
        raw_best = data["raw_best_idx"]
        chosen = data["chosen_idx"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresh_vals, raw, alpha=0.4, label="Raw ARI", color="steelblue")
        ax.plot(thresh_vals, smooth, linewidth=2, label="Smoothed ARI", color="darkblue")
        ax.axvline(thresh_vals[raw_best], color="red", linestyle=":", alpha=0.7, label=f"Raw max (t={thresh_vals[raw_best]:.3f})")
        ax.axvline(thresh_vals[chosen], color="green", linestyle="--", linewidth=2, label=f"Chosen (t={thresh_vals[chosen]:.3f})")
        ax.set_xlabel("distance_threshold")
        ax.set_ylabel("ARI")
        ax.set_title(f"{dataset_name} — ARI vs threshold (Agglomerative average)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


if __name__ == "__main__":
    main()
