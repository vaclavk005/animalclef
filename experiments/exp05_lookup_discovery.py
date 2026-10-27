"""Experiment 05: Two-Phase Pipeline — Lookup + Discovery for Animal Re-ID.

AnimalCLEF combines:
1. Lookup: Re-identification against a known reference catalog (gallery).
   - Test/query embeddings are compared to gallery embeddings using 1-NN cosine similarity.
   - If max similarity >= tau_lookup, the image is assigned the known identity.
2. Discovery: Open-set clustering of novel, unseen individuals.
   - Images not matched in Phase 1 (max similarity < tau_lookup) are clustered using
     the top-performing clustering algorithm: Agglomerative Clustering (linkage='average')
     with tuned per-species distance thresholds from Exp 03.

Why this is critical for Adjusted Rand Index (ARI):
ARI harshly penalizes both under-clustering (merging distinct individuals into one group)
and over-clustering (splitting an individual into multiple groups). A strict lookup threshold
ensures high-precision re-identification without false merges, while discovery cleanly
clusters newly observed individuals.

Tuning:
Sweeps tau_lookup per species across [0.50, 1.00], smooths the validation ARI curve,
and applies stable selection (smoothed_peak / conservative) to identify optimal lookup thresholds.
"""

from __future__ import annotations

import argparse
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
    _moving_average,
    evaluate,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Constants & Best Discovery Configurations (from Exp 03)
# ---------------------------------------------------------------------------

EXP_ID = "exp05_lookup_discovery"
LOOKUP_GRID = np.linspace(0.50, 1.00, 51)

DISCOVERY_THRESHOLDS: dict[str, float] = {
    "LynxID2025": 0.58,
    "SalamanderID2025": 0.23,
    "SeaTurtleID2022": 0.38,
    "TexasHornedLizards": 0.38,
}
DISCOVERY_LINKAGE = "average"


# ---------------------------------------------------------------------------
# Two-Phase Pipeline Functions
# ---------------------------------------------------------------------------


def run_lookup(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    tau_lookup: float,
    precomputed_sim: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute Phase 1 (Lookup): Match query images against known gallery identities.

    Args:
        query_features: Embedding array for query images, shape (N_q, D).
        gallery_features: Embedding array for gallery images, shape (N_g, D).
        gallery_labels: Known identity labels for gallery images, shape (N_g,).
        tau_lookup: Similarity threshold. Matches with cosine similarity >= tau_lookup
            are assigned the known identity.
        precomputed_sim: Optional precomputed query-to-gallery cosine similarity matrix,
            shape (N_q, N_g).

    Returns:
        Tuple of:
            - matched_mask: Boolean array of length N_q indicating matched samples.
            - matched_labels: Array of length N_q containing the assigned gallery identity
              for matched samples (empty string or unassigned for non-matched).
            - max_sims: Array of length N_q with the maximum cosine similarity to gallery.
    """
    sim_matrix = (
        precomputed_sim
        if precomputed_sim is not None
        else cosine_similarity(query_features, gallery_features)
    )
    max_sims = np.max(sim_matrix, axis=1)
    best_indices = np.argmax(sim_matrix, axis=1)
    matched_labels = gallery_labels[best_indices]
    matched_mask = max_sims >= tau_lookup

    return matched_mask, matched_labels, max_sims


def run_discovery(
    unmatched_features: np.ndarray,
    distance_threshold: float,
    linkage: str = "average",
    dist_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Execute Phase 2 (Discovery): Cluster unmatched query images into new identities.

    Args:
        unmatched_features: Embedding array for unmatched query images, shape (N_u, D).
        distance_threshold: Linkage distance threshold for AgglomerativeClustering.
        linkage: Linkage criterion (default: 'average').
        dist_matrix: Optional precomputed cosine distance matrix, shape (N_u, N_u).

    Returns:
        1D integer array of cluster labels of shape (N_u,).
    """
    n_samples = len(unmatched_features)
    if n_samples == 0:
        return np.array([], dtype=int)
    if n_samples == 1:
        return np.array([0], dtype=int)

    if dist_matrix is None:
        sim = cosine_similarity(unmatched_features)
        dist_matrix = np.clip(1.0 - sim, 0.0, 2.0)

    model = AgglomerativeClustering(
        metric="precomputed",
        linkage=linkage,
        distance_threshold=float(distance_threshold),
        n_clusters=None,
    )
    return model.fit_predict(dist_matrix)


def predict_two_stage(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    tau_lookup: float,
    discovery_threshold: float,
    linkage: str = "average",
    precomputed_sim_g: np.ndarray | None = None,
    precomputed_dist_q: np.ndarray | None = None,
    dataset_name: str = "",
) -> np.ndarray:
    """Run full two-stage pipeline and return cluster labels for all query images.

    Args:
        query_features: Shape (N_q, D).
        gallery_features: Shape (N_g, D).
        gallery_labels: Shape (N_g,).
        tau_lookup: Threshold for Phase 1 (Lookup).
        discovery_threshold: Distance threshold for Phase 2 (Discovery).
        linkage: Linkage criterion for discovery.
        precomputed_sim_g: Optional query-to-gallery similarity matrix (N_q, N_g).
        precomputed_dist_q: Optional query-to-query distance matrix (N_q, N_q).
        dataset_name: Dataset identifier for label namespace prefix.

    Returns:
        1D array of string cluster labels of shape (N_q,).
    """
    n_query = len(query_features)
    matched_mask, matched_labels, _ = run_lookup(
        query_features=query_features,
        gallery_features=gallery_features,
        gallery_labels=gallery_labels,
        tau_lookup=tau_lookup,
        precomputed_sim=precomputed_sim_g,
    )

    labels = np.empty(n_query, dtype=object)

    # Phase 1: Assign matched samples
    if np.any(matched_mask):
        prefix = f"known_{dataset_name}_" if dataset_name else "known_"
        labels[matched_mask] = [f"{prefix}{lbl}" for lbl in matched_labels[matched_mask]]

    # Phase 2: Cluster unmatched samples
    unmatched_indices = np.where(~matched_mask)[0]
    n_unmatched = len(unmatched_indices)

    if n_unmatched > 0:
        sub_dist = (
            precomputed_dist_q[np.ix_(unmatched_indices, unmatched_indices)]
            if precomputed_dist_q is not None
            else None
        )
        discovery_labels = run_discovery(
            unmatched_features=query_features[unmatched_indices],
            distance_threshold=discovery_threshold,
            linkage=linkage,
            dist_matrix=sub_dist,
        )
        prefix = f"disc_{dataset_name}_" if dataset_name else "disc_"
        labels[unmatched_indices] = [f"{prefix}{dl}" for dl in discovery_labels]

    return labels


# ---------------------------------------------------------------------------
# Stable Parameter Selection for Similarity Thresholds
# ---------------------------------------------------------------------------


def find_stable_lookup_param(
    param_grid: np.ndarray,
    ari_scores: np.ndarray,
    window: int = 5,
    plateau_frac: float = 0.95,
    mode: str = "smoothed_peak",
) -> tuple[float, int, np.ndarray]:
    """Find a stable lookup similarity threshold from grid search.

    Modes:
    - 'smoothed_peak': Argmax of the moving-average smoothed curve.
    - 'conservative': Upper 75th percentile of the plateau (>= plateau_frac * peak).
    - 'raw_best': Exact argmax of raw ARI scores.

    Args:
        param_grid: 1D array of similarity thresholds (ascending order).
        ari_scores: 1D array of validation ARI scores corresponding to param_grid.
        window: Moving average smoothing window size.
        plateau_frac: Fraction of smoothed peak defining the plateau region.
        mode: Selection strategy ('smoothed_peak', 'conservative', or 'raw_best').

    Returns:
        Tuple of (chosen_param, chosen_index, smoothed_scores).
    """
    scores = np.array(ari_scores, dtype=float)
    if len(param_grid) != len(scores):
        raise ValueError("param_grid and ari_scores lengths must match")

    smoothed = _moving_average(scores, window)
    peak_idx = int(np.argmax(smoothed))
    peak_val = smoothed[peak_idx]

    if peak_val <= 0 or mode == "raw_best":
        raw_idx = int(np.argmax(scores))
        return float(param_grid[raw_idx]), raw_idx, smoothed

    if mode == "smoothed_peak":
        return float(param_grid[peak_idx]), peak_idx, smoothed

    plateau_mask = smoothed >= plateau_frac * peak_val
    plateau_indices = np.where(plateau_mask)[0]

    if len(plateau_indices) < 3:
        return float(param_grid[peak_idx]), peak_idx, smoothed

    conservative_idx = plateau_indices[int(len(plateau_indices) * 0.75)]
    return float(param_grid[conservative_idx]), int(conservative_idx), smoothed


# ---------------------------------------------------------------------------
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment05(BaseExperiment):
    """Two-Phase Pipeline: 1-NN Lookup + Agglomerative Discovery."""

    exp_id = EXP_ID
    method_name = "Two-Phase Lookup+Discovery (smoothed_peak)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3"

    def __init__(self, selection_mode: str = "smoothed_peak") -> None:
        super().__init__()
        self.selection_mode = selection_mode

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        """Run validation grid sweep over tau_lookup and select stable operating points."""
        print("=" * 75)
        print(f"AnimalCLEF 2026 — Experiment 05: Lookup + Discovery Pipeline ({self.selection_mode})")
        print("=" * 75)

        predictions: dict[int, str] = {}
        best_tau_lookup: dict[str, float] = {}
        stats_per_species: dict[str, dict[str, Any]] = {}
        curve_data: dict[str, dict[str, Any]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            print(f"\n--- Tuning {dataset_name} ---")
            g_emb, g_ids, g_lbls = self.get_gallery(dataset_name)
            q_emb, q_ids, q_lbls = self.get_query(dataset_name)
            discovery_thresh = DISCOVERY_THRESHOLDS[dataset_name]

            print(
                f"  Gallery: {len(g_ids)} images ({len(np.unique(g_lbls))} IDs), "
                f"Query: {len(q_ids)} images ({len(np.unique(q_lbls))} IDs)"
            )
            print(f"  Discovery: Agglomerative (linkage={DISCOVERY_LINKAGE}, threshold={discovery_thresh})")

            # Precompute similarity and distance matrices
            sim_gallery = cosine_similarity(q_emb, g_emb)
            sim_query = cosine_similarity(q_emb)
            dist_query = np.clip(1.0 - sim_query, 0.0, 2.0)

            # Baseline: Pure Discovery (tau_lookup = 1.01, no gallery lookup)
            baseline_pred = predict_two_stage(
                query_features=q_emb,
                gallery_features=g_emb,
                gallery_labels=g_lbls,
                tau_lookup=1.01,
                discovery_threshold=discovery_thresh,
                linkage=DISCOVERY_LINKAGE,
                precomputed_sim_g=sim_gallery,
                precomputed_dist_q=dist_query,
                dataset_name=dataset_name,
            )
            baseline_ari = adjusted_rand_score(q_lbls, baseline_pred)

            # Sweep tau_lookup grid
            ari_scores: list[float] = []
            for tau in LOOKUP_GRID:
                pred = predict_two_stage(
                    query_features=q_emb,
                    gallery_features=g_emb,
                    gallery_labels=g_lbls,
                    tau_lookup=float(tau),
                    discovery_threshold=discovery_thresh,
                    linkage=DISCOVERY_LINKAGE,
                    precomputed_sim_g=sim_gallery,
                    precomputed_dist_q=dist_query,
                    dataset_name=dataset_name,
                )
                ari_scores.append(float(adjusted_rand_score(q_lbls, pred)))

            ari_arr = np.array(ari_scores)
            raw_best_idx = int(np.argmax(ari_arr))
            raw_best_tau = float(LOOKUP_GRID[raw_best_idx])
            raw_best_ari = float(ari_arr[raw_best_idx])

            # Stable selection
            chosen_tau, chosen_idx, smoothed = find_stable_lookup_param(
                LOOKUP_GRID, ari_arr, mode=self.selection_mode
            )
            chosen_ari = float(ari_arr[chosen_idx])

            best_tau_lookup[dataset_name] = round(chosen_tau, 3)

            # Final predictions with chosen parameters
            final_preds = predict_two_stage(
                query_features=q_emb,
                gallery_features=g_emb,
                gallery_labels=g_lbls,
                tau_lookup=chosen_tau,
                discovery_threshold=discovery_thresh,
                linkage=DISCOVERY_LINKAGE,
                precomputed_sim_g=sim_gallery,
                precomputed_dist_q=dist_query,
                dataset_name=dataset_name,
            )

            matched_mask, matched_labels, _ = run_lookup(
                q_emb, g_emb, g_lbls, chosen_tau, precomputed_sim=sim_gallery
            )
            n_matched = int(np.sum(matched_mask))
            n_unmatched = len(q_ids) - n_matched
            lookup_acc = (
                float(np.mean(matched_labels[matched_mask] == q_lbls[matched_mask]))
                if n_matched > 0
                else 0.0
            )

            for img_id, pred_label in zip(q_ids, final_preds):
                predictions[int(img_id)] = pred_label

            print(
                f"  Baseline (Pure Discovery) ARI: {baseline_ari:.4f}\n"
                f"  Raw Peak   : tau={raw_best_tau:.3f} (ARI={raw_best_ari:.4f})\n"
                f"  Chosen ({self.selection_mode}): tau={chosen_tau:.3f} (ARI={chosen_ari:.4f})\n"
                f"  Lookup Stat: {n_matched}/{len(q_ids)} matched ({lookup_acc:.1%} accuracy), "
                f"{n_unmatched} to discovery"
            )

            stats_per_species[dataset_name] = {
                "baseline_discovery_ari": round(baseline_ari, 6),
                "raw_best_tau": round(raw_best_tau, 3),
                "raw_best_ari": round(raw_best_ari, 6),
                "chosen_tau": round(chosen_tau, 3),
                "chosen_ari": round(chosen_ari, 6),
                "n_query": len(q_ids),
                "n_matched_lookup": n_matched,
                "n_unmatched_discovery": n_unmatched,
                "lookup_precision": round(lookup_acc, 4),
                "discovery_threshold": discovery_thresh,
            }

            curve_data[dataset_name] = {
                "tau_values": LOOKUP_GRID.tolist(),
                "raw_ari": ari_arr.tolist(),
                "smoothed_ari": smoothed.tolist(),
                "raw_best_idx": raw_best_idx,
                "chosen_idx": chosen_idx,
            }

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params: dict[str, Any] = {
            "tau_lookup_per_species": best_tau_lookup,
            "discovery_thresholds": DISCOVERY_THRESHOLDS,
            "discovery_linkage": DISCOVERY_LINKAGE,
            "lookup_grid": "0.50-1.00 (51 steps)",
            "selection_mode": self.selection_mode,
            "species_stats": stats_per_species,
        }
        notes = (
            f"Two-phase Lookup + Discovery pipeline (selection={self.selection_mode}). Phase 1 matches query "
            "images against gallery via 1-NN cosine similarity (tau_lookup). Phase 2 clusters unmatched "
            "images via AgglomerativeClustering (linkage='average', Exp 03 thresholds)."
        )

        print("\n" + "=" * 75)
        print(f"EXPERIMENT SUMMARY: {self.exp_id}")
        print(f"Scores: {scores}")
        print(f"Tuned Lookup Thresholds: {best_tau_lookup}")
        print("=" * 75 + "\n")

        _save_curve_plots(self.exp_id, curve_data)

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using tuned lookup and discovery parameters."""
        tau_lookup_dict = params.get("tau_lookup_per_species", {})
        disc_thresholds = params.get("discovery_thresholds", DISCOVERY_THRESHOLDS)
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            test_features, test_img_ids = self.load_test_features(dataset_name)

            if dataset_name in DATASETS_WITH_LABELS:
                train_features, _, train_labels = self.load_train_features(dataset_name)
                tau = float(tau_lookup_dict.get(dataset_name, 1.0))
                disc_th = float(disc_thresholds[dataset_name])

                preds = predict_two_stage(
                    query_features=test_features,
                    gallery_features=train_features,
                    gallery_labels=train_labels,
                    tau_lookup=tau,
                    discovery_threshold=disc_th,
                    linkage=DISCOVERY_LINKAGE,
                    dataset_name=dataset_name,
                )
                matched_mask, _, _ = run_lookup(
                    test_features, train_features, train_labels, tau
                )
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images -> "
                    f"{np.sum(matched_mask)} lookup matches (tau={tau:.2f}), "
                    f"{len(test_img_ids) - np.sum(matched_mask)} to discovery"
                )
            else:
                disc_th = float(disc_thresholds.get(dataset_name, 0.38))
                sim_test = cosine_similarity(test_features)
                dist_test = np.clip(1.0 - sim_test, 0.0, 2.0)
                model = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=DISCOVERY_LINKAGE,
                    distance_threshold=disc_th,
                    n_clusters=None,
                )
                disc_labels = model.fit_predict(dist_test)
                preds = [f"disc_{dataset_name}_{d}" for d in disc_labels]
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images -> "
                    f"100% discovery ({len(np.unique(disc_labels))} clusters)"
                )

            test_preds[dataset_name] = (test_img_ids, preds)

        return test_preds


def _save_curve_plots(exp_id: str, curve_data: dict[str, dict[str, Any]]) -> None:
    """Save per-species ARI vs tau_lookup curve plots."""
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
        tau_vals = data["tau_values"]
        raw = data["raw_ari"]
        smooth = data["smoothed_ari"]
        raw_best = data["raw_best_idx"]
        chosen = data["chosen_idx"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(tau_vals, raw, alpha=0.45, label="Raw ARI", color="steelblue")
        ax.plot(tau_vals, smooth, linewidth=2, label="Smoothed ARI", color="darkblue")
        ax.axvline(
            tau_vals[raw_best],
            color="crimson",
            linestyle=":",
            alpha=0.7,
            label=f"Raw max (tau={tau_vals[raw_best]:.3f})",
        )
        ax.axvline(
            tau_vals[chosen],
            color="forestgreen",
            linestyle="--",
            linewidth=2,
            label=f"Chosen (tau={tau_vals[chosen]:.3f})",
        )
        ax.set_xlabel("Lookup Similarity Threshold (tau_lookup)")
        ax.set_ylabel("Adjusted Rand Index (ARI)")
        ax.set_title(f"{dataset_name} — ARI vs tau_lookup (Lookup + Discovery Pipeline)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / f"ari_curve_{dataset_name}.png", dpi=120)
        plt.close(fig)

    print(f"[log] ARI curve plots saved to {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 05: Lookup + Discovery Pipeline.")
    parser.add_argument(
        "--selection-mode",
        type=str,
        default="smoothed_peak",
        choices=["smoothed_peak", "conservative", "raw_best"],
        help="Strategy to pick tau_lookup from the grid (default: smoothed_peak)",
    )
    parser.add_argument(
        "--submission",
        action="store_true",
        help="Generate competition submission CSV after validation",
    )
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Generate submission directly from runs/<exp_id>/config.json without re-running validation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output path for submission CSV",
    )
    args = parser.parse_args()

    exp = Experiment05(selection_mode=args.selection_mode)
    if args.from_cache:
        exp.generate_submission_from_cache(output_path=args.output)
    else:
        exp.execute(generate_sub=args.submission, output_path=args.output)


if __name__ == "__main__":
    main()
