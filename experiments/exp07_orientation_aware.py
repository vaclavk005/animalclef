"""Experiment 07: Orientation-Aware Re-ID (Without Model Fusion).

Subclasses BaseExperiment to provide:
- Orientation-constrained Lookup (prevents cross-orientation false matches).
- Orientation-separated Discovery clustering for Salamander (top vs. right).
- Full validation, parameter tuning, artifact logging.
- Built-in submission generation:
  python -m experiments.exp07_orientation_aware --submission
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import (
    DATASETS_WITH_LABELS,
    RUNS_DIR,
    evaluate,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

EXP_ID = "exp07_orientation_aware"

TAU_GRIDS: dict[str, np.ndarray] = {
    "LynxID2025": np.linspace(0.58, 0.70, 13),
    "SalamanderID2025": np.linspace(0.76, 0.88, 13),
    "SeaTurtleID2022": np.linspace(0.85, 1.00, 16),
}
MARGIN_GRID = [0.00, 0.01, 0.015, 0.02, 0.03]

DISCOVERY_THRESHOLDS: dict[str, Any] = {
    "LynxID2025": 0.58,
    "SalamanderID2025": {"top": 0.25, "right": 0.23, "default": 0.23},
    "SeaTurtleID2022": 0.38,
    "TexasHornedLizards": 0.29,
}
DISCOVERY_LINKAGE = "average"


def build_orientation_compatibility_mask(
    query_orientations: np.ndarray,
    gallery_orientations: np.ndarray,
) -> np.ndarray:
    """Build boolean compatibility mask between query and gallery orientations."""
    q_str = np.where(pd.isna(query_orientations), "unknown", query_orientations.astype(str))
    g_str = np.where(pd.isna(gallery_orientations), "unknown", gallery_orientations.astype(str))
    match = q_str[:, None] == g_str[None, :]
    wildcard = (q_str[:, None] == "unknown") | (g_str[None, :] == "unknown")
    return match | wildcard


def compute_orientation_masked_margins(
    sim_matrix: np.ndarray,
    compat_mask: np.ndarray,
    gallery_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute s1, s2, margin, and best identity with orientation masking."""
    masked_sim = np.where(compat_mask, sim_matrix, -1.0)
    unique_ids = np.unique(gallery_labels)
    n_unique = len(unique_ids)

    sim_per_id = np.zeros((sim_matrix.shape[0], n_unique), dtype=np.float32)
    for i, uid in enumerate(unique_ids):
        mask = gallery_labels == uid
        sim_per_id[:, i] = np.max(masked_sim[:, mask], axis=1)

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


def predict_orientation_two_stage(
    s1: np.ndarray,
    margin: np.ndarray,
    best_labels: np.ndarray,
    tau_lookup: float,
    delta_margin: float,
    dist_matrix_q: np.ndarray,
    query_orientations: np.ndarray,
    dataset_name: str,
    disc_threshold: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute orientation-aware Lookup + Discovery."""
    n_query = len(s1)
    matched_mask = (s1 >= tau_lookup) & (margin >= delta_margin)
    labels = np.empty(n_query, dtype=object)

    if np.any(matched_mask):
        prefix = f"known_{dataset_name}_"
        labels[matched_mask] = [f"{prefix}{lbl}" for lbl in best_labels[matched_mask]]

    unmatched_indices = np.where(~matched_mask)[0]
    n_unmatched = len(unmatched_indices)

    if n_unmatched > 0:
        if dataset_name == "SalamanderID2025" and isinstance(disc_threshold, dict):
            unm_orient = query_orientations[unmatched_indices]
            th_top = float(disc_threshold.get("top", 0.25))
            th_right = float(disc_threshold.get("right", 0.23))
            th_default = float(disc_threshold.get("default", 0.23))

            top_idx = unmatched_indices[unm_orient == "top"]
            right_idx = unmatched_indices[unm_orient == "right"]
            other_idx = unmatched_indices[(unm_orient != "top") & (unm_orient != "right")]

            if len(top_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(top_idx, top_idx)]
                disc = AgglomerativeClustering(metric="precomputed", linkage=DISCOVERY_LINKAGE, distance_threshold=th_top, n_clusters=None).fit_predict(sub_d)
                labels[top_idx] = [f"disc_{dataset_name}_top_{d}" for d in disc]
            elif len(top_idx) == 1:
                labels[top_idx] = [f"disc_{dataset_name}_top_0"]

            if len(right_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(right_idx, right_idx)]
                disc = AgglomerativeClustering(metric="precomputed", linkage=DISCOVERY_LINKAGE, distance_threshold=th_right, n_clusters=None).fit_predict(sub_d)
                labels[right_idx] = [f"disc_{dataset_name}_right_{d}" for d in disc]
            elif len(right_idx) == 1:
                labels[right_idx] = [f"disc_{dataset_name}_right_0"]

            if len(other_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(other_idx, other_idx)]
                disc = AgglomerativeClustering(metric="precomputed", linkage=DISCOVERY_LINKAGE, distance_threshold=th_default, n_clusters=None).fit_predict(sub_d)
                labels[other_idx] = [f"disc_{dataset_name}_other_{d}" for d in disc]
            elif len(other_idx) == 1:
                labels[other_idx] = [f"disc_{dataset_name}_other_0"]

        else:
            th_val = float(disc_threshold)
            sub_d = dist_matrix_q[np.ix_(unmatched_indices, unmatched_indices)]
            if n_unmatched == 1:
                labels[unmatched_indices] = [f"disc_{dataset_name}_0"]
            else:
                model = AgglomerativeClustering(metric="precomputed", linkage=DISCOVERY_LINKAGE, distance_threshold=th_val, n_clusters=None)
                disc = model.fit_predict(sub_d)
                labels[unmatched_indices] = [f"disc_{dataset_name}_{d}" for d in disc]

    return labels, matched_mask


# ---------------------------------------------------------------------------
# Experiment Class Implementation
# ---------------------------------------------------------------------------


class Experiment07(BaseExperiment):
    """Experiment 07: Orientation-Aware Re-ID (Without Model Fusion)."""

    exp_id = EXP_ID
    method_name = "Orientation-Aware Two-Phase (No Fusion)"

    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        print("=" * 75)
        print("AnimalCLEF 2026 — Experiment 07: Orientation-Aware Re-ID (No Fusion)")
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

            q_orient = self.meta_indexed.loc[q_ids, "orientation"].values
            g_orient = self.meta_indexed.loc[g_ids, "orientation"].values

            compat_mask = build_orientation_compatibility_mask(q_orient, g_orient)
            sim_gallery = cosine_similarity(q_emb, g_emb)
            sim_query = cosine_similarity(q_emb)
            dist_query = np.clip(1.0 - sim_query, 0.0, 2.0)

            s1, s2, margins, best_labels = compute_orientation_masked_margins(
                sim_matrix=sim_gallery,
                compat_mask=compat_mask,
                gallery_labels=g_lbls,
            )

            best_ari = -1.0
            best_tau = float(TAU_GRIDS[dataset_name][0])
            best_delta = 0.0
            best_matched = 0
            best_acc = 0.0
            ds_records: list[dict[str, Any]] = []

            for tau in TAU_GRIDS[dataset_name]:
                for delta in MARGIN_GRID:
                    preds, mask = predict_orientation_two_stage(
                        s1=s1,
                        margin=margins,
                        best_labels=best_labels,
                        tau_lookup=float(tau),
                        delta_margin=float(delta),
                        dist_matrix_q=dist_query,
                        query_orientations=q_orient,
                        dataset_name=dataset_name,
                        disc_threshold=disc_thresh,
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

            final_preds, _ = predict_orientation_two_stage(
                s1=s1,
                margin=margins,
                best_labels=best_labels,
                tau_lookup=best_tau,
                delta_margin=best_delta,
                dist_matrix_q=dist_query,
                query_orientations=q_orient,
                dataset_name=dataset_name,
                disc_threshold=disc_thresh,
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
            "Orientation-aware two-phase pipeline without model fusion. "
            "Cross-orientation matching is masked in Lookup. Salamander uses "
            "top/right orientation-separated discovery clustering."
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
            test_orients = (
                self.meta_indexed.loc[test_img_ids, "orientation"].values
                if "orientation" in self.meta_indexed.columns
                else np.array(["unknown"] * len(test_img_ids))
            )

            if dataset_name in DATASETS_WITH_LABELS:
                train_features, train_img_ids, train_labels = self.load_train_features(dataset_name)
                train_orients = self.meta_indexed.loc[train_img_ids, "orientation"].values

                cfg = best_configs.get(dataset_name, {"tau_lookup": 1.0, "delta_margin": 0.0})
                tau = float(cfg.get("tau_lookup", 1.0))
                delta = float(cfg.get("delta_margin", 0.0))

                sim_matrix = cosine_similarity(test_features, train_features)
                dist_test = np.clip(1.0 - cosine_similarity(test_features), 0.0, 2.0)
                compat_mask = build_orientation_compatibility_mask(test_orients, train_orients)

                s1, s2, margins, best_labels = compute_orientation_masked_margins(
                    sim_matrix=sim_matrix,
                    compat_mask=compat_mask,
                    gallery_labels=train_labels,
                )

                disc_th = disc_thresholds[dataset_name]
                preds, mask = predict_orientation_two_stage(
                    s1=s1,
                    margin=margins,
                    best_labels=best_labels,
                    tau_lookup=tau,
                    delta_margin=delta,
                    dist_matrix_q=dist_test,
                    query_orientations=test_orients,
                    dataset_name=dataset_name,
                    disc_threshold=disc_th,
                )
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images -> "
                    f"{np.sum(mask)} lookup matches (tau={tau:.2f}, delta={delta:.3f}), "
                    f"{len(test_img_ids) - np.sum(mask)} to discovery"
                )
            else:
                # TexasHornedLizards -> 100% Discovery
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
    Experiment07().cli()


if __name__ == "__main__":
    main()
