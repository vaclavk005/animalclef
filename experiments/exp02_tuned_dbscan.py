"""Experiment 02: DBSCAN with per-species eps tuning (stable plateau selection).

Same DBSCAN approach as the baseline but sweeps eps per species on the
query validation set. Instead of naive argmax, uses smoothed plateau
detection with a conservative bias toward smaller eps (= more clusters
= over-clustering, which is safer for ARI).
"""

from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.cluster import DBSCAN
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
# Starter-notebook helpers
# ---------------------------------------------------------------------------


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

EPS_GRID = np.linspace(0.05, 0.65, 61)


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

        # Sweep eps and record ARI
        ari_scores = []
        for eps in EPS_GRID:
            labels = run_dbscan(sim_matrix, eps)
            ari = adjusted_rand_score(true_labels, labels)
            ari_scores.append(ari)

        ari_arr = np.array(ari_scores)
        raw_best_idx = int(np.argmax(ari_arr))

        # Stable plateau selection (conservative = smaller eps = more clusters)
        chosen_eps, chosen_idx, smoothed = find_stable_param(EPS_GRID, ari_arr)

        # Get final labels with chosen eps
        final_labels = run_dbscan(sim_matrix, chosen_eps)
        best_params[dataset_name] = round(chosen_eps, 3)

        print(
            f"  {dataset_name}: "
            f"raw_best_eps={EPS_GRID[raw_best_idx]:.3f} (ARI={ari_arr[raw_best_idx]:.4f}), "
            f"stable_eps={chosen_eps:.3f} (ARI={ari_arr[chosen_idx]:.4f})"
        )

        # Save curve data for artifacts
        curve_data[dataset_name] = {
            "eps_values": EPS_GRID.tolist(),
            "raw_ari": ari_arr.tolist(),
            "smoothed_ari": smoothed.tolist(),
            "raw_best_idx": raw_best_idx,
            "chosen_idx": chosen_idx,
        }

        for img_id, label in zip(img_ids, final_labels):
            predictions[int(img_id)] = f"cluster_{dataset_name}_{label}"

    scores = evaluate(predictions, val_splits, metadata)

    exp_id = "exp02_tuned_dbscan"
    params = {
        "eps_per_species": best_params,
        "min_samples": 2,
        "eps_grid": "0.05-0.65 (61 steps)",
        "selection": "smoothed plateau, conservative (lower 25th pct)",
    }
    notes = "DBSCAN with per-species eps grid search, stable plateau selection"

    print(f"\n{'='*60}")
    print(f"Experiment: {exp_id}")
    print(f"Tuned eps: {best_params}")
    print(f"Scores: {scores}")
    print(f"{'='*60}\n")

    log_experiment(
        exp_id=exp_id,
        method="DBSCAN (tuned per species)",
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
    """Save per-species ARI-vs-eps curve plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping curve plots")
        return

    run_dir = RUNS_DIR / exp_id
    for dataset_name, data in curve_data.items():
        eps_vals = data["eps_values"]
        raw = data["raw_ari"]
        smooth = data["smoothed_ari"]
        raw_best = data["raw_best_idx"]
        chosen = data["chosen_idx"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(eps_vals, raw, alpha=0.4, label="Raw ARI", color="steelblue")
        ax.plot(eps_vals, smooth, linewidth=2, label="Smoothed ARI", color="darkblue")
        ax.axvline(eps_vals[raw_best], color="red", linestyle=":", alpha=0.7, label=f"Raw max (eps={eps_vals[raw_best]:.3f})")
        ax.axvline(eps_vals[chosen], color="green", linestyle="--", linewidth=2, label=f"Chosen (eps={eps_vals[chosen]:.3f})")
        ax.set_xlabel("eps")
        ax.set_ylabel("ARI")
        ax.set_title(f"{dataset_name} — ARI vs eps (DBSCAN)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


if __name__ == "__main__":
    main()
