"""Experiment 06: Margin-Aware Two-Phase Pipeline (Lookup with Lowe's Margin + Discovery).

Subclasses BaseExperiment to provide:
- Lowe's margin test (s1 >= tau) AND (s1 - s2 >= delta).
- Discovery clustering using Agglomerative Clustering (average linkage).
- Canonical formatting: cluster_{dataset}_{int_id}.
- Built-in submission generation:
  python -m experiments.exp06_margin_lookup --submission
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import DATASETS_WITH_LABELS, evaluate

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

EXP_ID = "exp06_margin_lookup"

TAU_GRIDS: dict[str, np.ndarray] = {
    "LynxID2025": np.linspace(0.55, 0.75, 21),
    "SalamanderID2025": np.linspace(0.75, 0.95, 21),
    "SeaTurtleID2022": np.linspace(0.85, 1.00, 16),
}
MARGIN_GRID = [0.00, 0.01, 0.015, 0.02, 0.03, 0.05]

DISCOVERY_THRESHOLDS: dict[str, float] = {
    "LynxID2025": 0.58,
    "SalamanderID2025": 0.23,
    "SeaTurtleID2022": 0.38,
    "TexasHornedLizards": 0.38,
}
DISCOVERY_LINKAGE = "average"


def compute_gallery_identity_margins(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    precomputed_sim: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-1 similarity, top-2 distinct identity similarity, margin, and best label."""
    sim = (
        precomputed_sim
        if precomputed_sim is not None
        else cosine_similarity(query_features, gallery_features)
    )
    unique_ids = np.unique(gallery_labels)
    n_unique = len(unique_ids)

    sim_per_id = np.zeros((len(query_features), n_unique), dtype=np.float32)
    for i, uid in enumerate(unique_ids):
        mask = gallery_labels == uid
        sim_per_id[:, i] = np.max(sim[:, mask], axis=1)

    if n_unique >= 2:
        part = np.partition(-sim_per_id, 1, axis=1)
        s1 = -part[:, 0]
        s2 = -part[:, 1]
    else:
        s1 = sim_per_id[:, 0]
        s2 = np.zeros_like(s1)

    best_idx = np.argmax(sim_per_id, axis=1)
    best_labels = unique_ids[best_idx]
    margin = s1 - s2

    return s1, s2, margin, best_labels


def predict_margin_two_stage(
    s1: np.ndarray,
    margin: np.ndarray,
    best_labels: np.ndarray,
    query_features: np.ndarray,
    tau_lookup: float,
    delta_margin: float,
    discovery_threshold: float,
    linkage: str = "average",
    precomputed_dist_q: np.ndarray | None = None,
    dataset_name: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Execute margin-filtered Lookup + Discovery pipeline."""
    n_query = len(query_features)
    matched_mask = (s1 >= tau_lookup) & (margin >= delta_margin)
    labels = np.empty(n_query, dtype=object)

    if np.any(matched_mask):
        prefix = f"known_{dataset_name}_" if dataset_name else "known_"
        labels[matched_mask] = [f"{prefix}{lbl}" for lbl in best_labels[matched_mask]]

    unmatched_indices = np.where(~matched_mask)[0]
    n_unmatched = len(unmatched_indices)

    if n_unmatched > 0:
        if precomputed_dist_q is not None:
            sub_dist = precomputed_dist_q[np.ix_(unmatched_indices, unmatched_indices)]
        else:
            unm_emb = query_features[unmatched_indices]
            sub_dist = np.clip(1.0 - cosine_similarity(unm_emb), 0.0, 2.0)

        if n_unmatched == 1:
            disc_labels = np.array([0])
        else:
            model = AgglomerativeClustering(
                metric="precomputed",
                linkage=linkage,
                distance_threshold=float(discovery_threshold),
                n_clusters=None,
            )
            disc_labels = model.fit_predict(sub_dist)

        prefix = f"disc_{dataset_name}_" if dataset_name else "disc_"
        labels[unmatched_indices] = [f"{prefix}{dl}" for dl in disc_labels]

    return labels, matched_mask


class Experiment06(BaseExperiment):
    """Experiment 06: Margin-Aware Two-Phase Pipeline."""

    exp_id = EXP_ID
    method_name = "Two-Phase Margin-Aware (Lookup Margin + Discovery)"

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        print("=" * 75)
        print("AnimalCLEF 2026 — Experiment 06: Margin-Aware Lookup + Discovery")
        print("=" * 75)

        predictions: dict[int, str] = {}
        best_configs: dict[str, dict[str, float]] = {}
        stats_per_species: dict[str, dict[str, Any]] = {}
        grid_results: dict[str, list[dict[str, Any]]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            print(f"\n--- Tuning {dataset_name} ---")
            g_emb, g_ids, g_lbls = self.get_gallery(dataset_name)
            q_emb, q_ids, q_lbls = self.get_query(dataset_name)
            disc_thresh = DISCOVERY_THRESHOLDS[dataset_name]

            sim_gallery = cosine_similarity(q_emb, g_emb)
            s1, s2, margins, best_labels = compute_gallery_identity_margins(
                query_features=q_emb,
                gallery_features=g_emb,
                gallery_labels=g_lbls,
                precomputed_sim=sim_gallery,
            )

            sim_query = cosine_similarity(q_emb)
            dist_query = np.clip(1.0 - sim_query, 0.0, 2.0)

            best_ari = -1.0
            best_tau = float(TAU_GRIDS[dataset_name][0])
            best_delta = 0.0
            best_matched = 0
            best_acc = 0.0
            ds_records: list[dict[str, Any]] = []

            for tau in TAU_GRIDS[dataset_name]:
                for delta in MARGIN_GRID:
                    preds, mask = predict_margin_two_stage(
                        s1=s1,
                        margin=margins,
                        best_labels=best_labels,
                        query_features=q_emb,
                        tau_lookup=float(tau),
                        delta_margin=float(delta),
                        discovery_threshold=disc_thresh,
                        linkage=DISCOVERY_LINKAGE,
                        precomputed_dist_q=dist_query,
                        dataset_name=dataset_name,
                    )
                    ari = float(adjusted_rand_score(q_lbls, preds))
                    n_m = int(np.sum(mask))
                    acc = float(np.mean(best_labels[mask] == q_lbls[mask])) if n_m > 0 else 0.0

                    ds_records.append({
                        "tau": round(float(tau), 3),
                        "delta": round(float(delta), 3),
                        "matched": n_m,
                        "accuracy": round(acc, 4),
                        "ari": round(ari, 6),
                    })

                    if ari > best_ari:
                        best_ari = ari
                        best_tau = float(tau)
                        best_delta = float(delta)
                        best_matched = n_m
                        best_acc = acc

            grid_results[dataset_name] = ds_records
            best_configs[dataset_name] = {
                "tau_lookup": round(best_tau, 3),
                "delta_margin": round(best_delta, 3),
            }

            final_preds, _ = predict_margin_two_stage(
                s1=s1,
                margin=margins,
                best_labels=best_labels,
                query_features=q_emb,
                tau_lookup=best_tau,
                delta_margin=best_delta,
                discovery_threshold=disc_thresh,
                linkage=DISCOVERY_LINKAGE,
                precomputed_dist_q=dist_query,
                dataset_name=dataset_name,
            )

            for img_id, pred_label in zip(q_ids, final_preds):
                predictions[int(img_id)] = pred_label

            print(
                f"  Tuned (tau, delta)         : tau={best_tau:.3f}, delta={best_delta:.3f} -> ARI={best_ari:.4f} "
                f"({best_matched} matched, {best_acc:.1%} acc)"
            )

            stats_per_species[dataset_name] = {
                "best_tau": round(best_tau, 3),
                "best_delta": round(best_delta, 3),
                "n_matched": best_matched,
                "lookup_precision": round(best_acc, 4),
                "ari": round(best_ari, 6),
            }

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params: dict[str, Any] = {
            "best_configs_per_species": best_configs,
            "discovery_thresholds": DISCOVERY_THRESHOLDS,
            "discovery_linkage": DISCOVERY_LINKAGE,
            "species_stats": stats_per_species,
        }
        notes = (
            "Margin-aware two-phase pipeline. Phase 1 applies Lowe's margin test "
            "(s1 >= tau AND s1 - s2 >= delta). Phase 2 clusters ambiguous and new images "
            "using AgglomerativeClustering (linkage='average')."
        )

        print("\n" + "=" * 75)
        print(f"EXPERIMENT SUMMARY: {self.exp_id}")
        print(f"Scores: {scores}")
        print(f"Tuned (tau, delta) per species: {best_configs}")
        print("=" * 75 + "\n")

        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using the validated parameters."""
        best_configs = params.get("best_configs_per_species", {})
        disc_thresholds = params.get("discovery_thresholds", DISCOVERY_THRESHOLDS)
        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            test_features, test_img_ids = self.load_test_features(dataset_name)

            if dataset_name in DATASETS_WITH_LABELS:
                train_features, _, train_labels = self.load_train_features(dataset_name)
                cfg = best_configs.get(dataset_name, {"tau_lookup": 1.0, "delta_margin": 0.0})
                tau = float(cfg.get("tau_lookup", 1.0))
                delta = float(cfg.get("delta_margin", 0.0))

                s1, s2, margins, best_labels = compute_gallery_identity_margins(
                    query_features=test_features,
                    gallery_features=train_features,
                    gallery_labels=train_labels,
                )

                disc_th = float(disc_thresholds[dataset_name])
                preds, mask = predict_margin_two_stage(
                    s1=s1,
                    margin=margins,
                    best_labels=best_labels,
                    query_features=test_features,
                    tau_lookup=tau,
                    delta_margin=delta,
                    discovery_threshold=disc_th,
                    linkage=DISCOVERY_LINKAGE,
                    dataset_name=dataset_name,
                )
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images -> "
                    f"{np.sum(mask)} lookup matches (tau={tau:.2f}, delta={delta:.3f}), "
                    f"{len(test_img_ids) - np.sum(mask)} to discovery"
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


def main() -> None:
    Experiment06().cli()


if __name__ == "__main__":
    main()
